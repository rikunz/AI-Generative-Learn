# R46 — LLMOps, Produk, Karier Riset & Capstone
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m46-llmops-capstone/ • Status: final

## 0. Ringkasan untuk builder

1. **Pesan inti:** model hanya satu kotak di antara delapan (antarmuka, gateway, orkestrasi, retrieval, model, tool, penyimpanan, pemantauan). Buka halaman dengan tiga insiden primer yang tidak berasal dari bobot model: bug infrastruktur Claude Agu–Sep 2025 (routing, konfigurasi TPU, compiler), layanan *telemetri* yang menjatuhkan semua layanan OpenAI 11 Des 2024, dan dokumen beracun di retrieval (prompt injection tidak langsung, M43).
2. **Aha moment utama (lab gerbang):** dengan 200 soal dan kualitas sama persis, gerbang naif "skor turun = gagal" gagal **45,5%** kali; di 20 PR peluang setidaknya satu merah palsu 99,9995%. Gerbang ber-CI hanya gagal palsu 2,6%, tetapi meloloskan regresi 3 poin 72,6% kali. **Tidak ada aturan yang menutupi n kecil.**
3. **Rekomendasi desain:** gerbang tiga hasil LOLOS / RAGU / GAGAL (GAGAL bila batas atas CI < 0; LOLOS bila batas bawah > −m; selain itu RAGU). RAGU hilang di atas \(n^*=4z^2d/m^2\approx1.707\) soal berpasangan (d 0,10, m 0,03). Contoh nyata: 1-gram vs 3-gram Bahasa Mini sama-sama 31/78 tetapi 42 soal berganti → RAGU, bukan "setara".
4. **Hitungan wajib sudah dihitung dan dicek:** MDE/ambang tertandai (tabel n 50–2.000), peluang gagal palsu eksak + simulasi mulberry32 (seed 46), anggaran bulanan dengan/tanpa routing ($22.000 → $8.525 → $5.587 dengan cache), ukuran kanari 0,5% → 1,0% keluhan (1.711 permintaan, ±8 jam pada kanari 5% dari 100.000/hari), aturan tiga.
5. **Gateway:** routing (aturan, kaskade, router terlatih), retry hanya untuk error sementara, circuit breaker tiga keadaan, token bucket, anggaran per kunci. Demo `gateway_mini.py` [dijalankan]: sukses tetap 60/60 saat penyedia A mati, tetapi p95 naik 2,98 → 11,00 dtk (27,40 dtk dengan half-open naif). Badai retry: beban r + 1 kali saat penyedia mati.
6. **Gateway = komponen paling sensitif:** litellm terkena insiden rantai pasok (advisori PYSEC-2026-2, Mar 2026). Ajarkan pin versi + hash dan rotasi kunci.
7. **Observability:** konvensi OpenTelemetry GenAI kini di repo terpisah `semantic-conventions-genai` (v0.1.0, 21 Nov 2026, status Development). Nama span `chat {model}` (CLIENT), `execute_tool {tool}`, `invoke_agent {agent}`; konten default **tidak dicatat** (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=NO_CONTENT`). Demo `jejak_contoh.py` [dijalankan] dengan OTel SDK 1.46.2.
8. **Jebakan API:** paket Python `opentelemetry-semantic-conventions` 0.67b2 menandai konstanta GEN_AI_* "moved" dan masih memakai nama metrik lama; tulis string atribut dari repo baru. `get_finished_spans()` berurutan menurut selesai, bukan mulai.
9. **Alat 2025–2026 sering berpindah pemilik:** Langfuse → ClickHouse, Helicone → Mintlify (maintenance mode), Traceloop → ServiceNow, Promptfoo → OpenAI, Humanloop ditutup; Phoenix berlisensi Elastic-2.0 (bukan OSI). Pesan: instrumentasi berbasis OpenTelemetry agar bisa pindah backend.
10. **Tangga adaptasi:** prompt → RAG → fine-tuning → agent, naik hanya bila gerbang membuktikan anak tangga sebelumnya tidak cukup (usaha ±10× per tingkat, aturan praktis Yan dkk. 2024). Per Des 2026 fine-tuning lewat API vendor tidak tersedia untuk model terbaru (FACTS).
11. **Rilis & rollback:** versi prompt tidak bisa diubah dan dicatat di jejak (`gen_ai.prompt.version`); shadow → kanari → bertahap; pemicu rollback ditulis sebelum rilis. Studi kasus: rollback GPT-4o April 2025 (eval luring dan A/B "looked good").
12. **Perubahan di sisi vendor (resmi):** Anthropic ≥ 60 hari pemberitahuan, ID tanpa tanggal = versi tersemat; OpenAI ≥ 6 bulan (GA) / 3 bulan (varian) / ±2 minggu (preview) dan anjuran cek `shutdown_date` di CI; Google "advance notice" tanpa angka.
13. **Karier:** tujuh peran dipetakan ke modul, dengan kutipan lowongan 24 Des 2026 (Anthropic 736 entri lowongan dengan 694 judul unik, OpenAI 885 entri dengan 832 judul unik) dan tanpa angka gaji. Kutipan kuat: "no research experience is required" (RE interpretability), "thinking twice before trusting a number" (RE eval).
14. **Meneliti:** baca tiga lintasan (Keshav 2007) → reproduksi (resep Karpathy 2019, laporkan seed dan interval) → menyumbang; hasil negatif ditulis. NeurIPS 2026 + MLRC menerima kegagalan mereproduksi (lewat TMLR).
15. **Capstone:** A GPT mini Indonesia (CPU ±2,4 jam untuk 1,87 juta parameter/40 juta token; GPU 124M ±1,3 jam di 1×H100, ±$6), B asisten RAG + agent (CPU ±27,5 menit per run eval 200 soal), C interpretability (CPU cukup; SAE sendiri ±8,5 menit A100). Rubrik 100 poin, skala 1–4.
16. **Lab paling bernilai:** `lab-gerbang-regresi` (vektor uji eksak + simulasi seed 46 di §7.2) dan `lab-arsitektur-produksi-3d` (simulasi deterministik dengan empat skenario dan vektor uji).
17. **Jebakan terbesar untuk builder:** jangan menulis angka uji dari kepala (satu vektor tebakan gagal saat dijalankan); jangan menulis "setara" untuk RAGU; jangan menyalin nama atribut OTel dari tutorial 2024; `test_eval_gate.py` bergantung pada `eval.py` M40 yang belum ada; periksa arah selisih `paired_diff`.

## 1. Urutan pengajaran yang direkomendasikan

Total 210 menit. Urutan mengikuti perjalanan sebuah fitur: dibangun (arsitektur, gateway) → diuji (CI) → diamati (observability, biaya) → diputuskan arah perbaikannya (tangga adaptasi) → dirilis dan bisa ditarik kembali → lalu dari produk ke orang: karier, meneliti, capstone. Bagian 1–7 adalah "LLMOps"; bagian 8–10 adalah "dari pembaca ke praktisi".

| # | Anchor | Isi inti | Lab / gambar | Menit |
|---|---|---|---|---|
| 0 | (pembuka, tanpa anchor baru) | Pertanyaan pemandu + tiga insiden nyata satu paragraf masing-masing: bug infrastruktur Claude Agu–Sep 2025, rollback GPT-4o April 2025, layanan telemetri yang menjatuhkan OpenAI 11 Des 2024. Pesannya: insiden jarang berasal dari bobot model. | — | 5 |
| 1 | `s-arsitektur-aplikasi` | Delapan komponen (antarmuka, gateway, orkestrasi, retrieval, model, tool, penyimpanan, pemantauan): tanggung jawab, metrik, mode gagal. "Kode model hanya sebagian kecil sistem" (Sculley dkk. 2015) versi LLM. | `lab-arsitektur-produksi-3d`, G1 | 25 |
| 2 | `s-gateway-routing` | Gateway: API seragam, routing aturan dan routing terlatih, retry + backoff + jitter, fallback, circuit breaker, batas laju token bucket, anggaran per kunci, log. Hitungan ketersediaan dan amplifikasi retry. Status alat per 24 Des 2026 (LiteLLM, Portkey, Agent Router). | demo `code/gateway_mini.py` | 20 |
| 3 | `s-evaluasi-di-ci` | Gerbang regresi: penurunan terkecil yang terdeteksi (MDE), peluang gagal palsu, kurva karakteristik operasi, gerbang tiga hasil (LOLOS/RAGU/GAGAL), evaluasi berderau, evaluasi daring. Statistik dasarnya milik M40; di sini dipakai untuk keputusan. | `lab-gerbang-regresi`, G2 | 30 |
| 4 | `s-observability-llm` | Jejak per permintaan (trace, span), konvensi OpenTelemetry GenAI (status Development, repo terpisah, rilis v0.1.0), apa yang dicatat, privasi konten (default tidak dicatat), alat aktif dan lisensinya. | G3, demo `code/jejak_contoh.py` | 20 |
| 5 | `s-kontrol-biaya` | Anggaran bulanan dari volume × biaya per tugas, dengan dan tanpa routing; tuas: routing, cache, batas keluaran, batch, pemangkasan konteks; peringatan anggaran. Rincian harga milik M45. | kalkulator kecil di halaman (memakai kalkulator M45) | 15 |
| 6 | `s-keputusan-adaptasi` | Tangga prompt → RAG → fine-tuning → agent: urutan mencoba, kriteria naik tangga, alasan berhenti; ketersediaan fine-tuning vendor per Des 2026. | `lab-pohon-keputusan`, G4 | 20 |
| 7 | `s-rilis-rollback` | Versi prompt dan model (ID tersemat), shadow → kanari → bertahap, pemicu rollback yang ditulis sebelum rilis, ukuran kanari dari laju keluhan a → b, aturan tiga; perubahan dan penghentian model di sisi vendor (kebijakan resmi Anthropic, OpenAI, Google). | `lab-kesiapan-produksi` | 25 |
| 8 | `s-karier` | Tujuh peran (peneliti, research engineer, applied engineer, infra inferensi, evaluasi, interpretability, keselamatan): pekerjaan, keterampilan, modul kursus yang melatihnya. Bukti dari lowongan 24 Des 2026, tanpa angka gaji. | G5 | 15 |
| 9 | `s-meneliti` | Membaca → mereproduksi → menyumbang: pertanyaan kecil, baseline adil, ablation, seed dan interval, hasil negatif, laporan jujur; jalur publikasi reproduksi (MLRC 2026 di NeurIPS lewat TMLR). | G6 | 15 |
| 10 | `s-capstone` | Tiga capstone (A GPT mini Indonesia, B asisten RAG + agent, C riset interpretability): tahapan, berkas `llm_mini`, bukti selesai, rubrik, jalur CPU dan GPU. | `lab-perencana-capstone` | 20 |

Alasan urutan: evaluasi di CI (3) diletakkan sebelum observability (4) karena gerbang luring adalah pagar pertama; observability lalu menyediakan data untuk evaluasi daring dan keluhan yang dipakai lagi di bagian rilis (7). Keputusan adaptasi (6) sengaja sesudah biaya (5): kriteria "volume dan latensi" di pohon keputusan butuh hitungan biaya. Tidak ada anchor wajib yang dihapus; bagian 0 hanyalah blok pembuka.

## 2. Penjelasan konsep inti

Konvensi angka: prosa memakai koma desimal; keluaran kode apa adanya. Semua hitungan bertanda `[dijalankan]` berasal dari `.work/scratch/riset-M46/gate_stats.py`, `gate_tiga.py`, `gateway_mini.py`, `jejak_contoh.py`, dan prototipe pytest (numpy 2.5.5, scipy 1.18.1, opentelemetry-sdk 1.46.2, pytest 9.2.0; 24 Des 2026).

### 2.1 Arsitektur aplikasi (`s-arsitektur-aplikasi`)

**Intuisi.** Demo adalah satu panggilan model yang kebetulan berhasil. Produk adalah ribuan panggilan per jam yang harus tetap berhasil ketika penyedia lambat, dokumen di indeks berubah, pengguna menempelkan data pribadi, dan tagihan naik. Sculley dkk. (NeurIPS 2015, "Hidden Technical Debt in Machine Learning Systems") menggambar kode ML sebagai kotak kecil di tengah infrastruktur besar dan merumuskan prinsip *changing anything changes everything*. Pada aplikasi LLM gambarnya sama: model hanya satu kotak.

**Definisi.** **LLMOps** (istilah milik modul ini) adalah praktik membangun, menguji, merilis, mengamati, dan memperbaiki aplikasi berbasis model bahasa secara berulang di produksi. Ia mewarisi MLOps (Shankar dkk. 2022, wawancara 18 ML engineer: keberhasilan ditentukan *velocity, validation, versioning*), dengan tiga perbedaan: model sering milik vendor dan bisa berubah atau dipensiunkan di luar kendali kita; keluaran berupa teks bebas sehingga mutu sulit diukur; dan biaya dibayar per token, sehingga biaya adalah metrik operasi harian.

**Arsitektur acuan delapan komponen** (dirangkum dari Chip Huyen, "Building A Generative AI Platform", 25 Jul 2024: konteks → guardrail → router dan gateway → cache → logika kompleks dan aksi tulis, lalu observability dan orkestrasi; disesuaikan dengan outline spesifikasi):

| Komponen | Tanggung jawab | Metrik utama | Mode gagal khas | Modul |
|---|---|---|---|---|
| Antarmuka | menerima masukan, streaming jawaban, tombol umpan balik | TTFT yang dirasakan, laju 👍/👎, laju keluhan | stream terputus, masukan terlalu panjang, umpan balik tidak terhubung ke jejak | M39 |
| Gateway | API seragam, routing, retry, fallback, batas laju, anggaran, kunci API, log | laju error per penyedia, latensi p95, biaya per kunci | satu titik gagal; badai retry; kunci bocor; paket tercemar (lihat §2.2) | M46 |
| Orkestrasi | alur kerja atau loop agent, pengelolaan konteks, pemanggilan tool | langkah per tugas, laju selesai tugas | loop tak berujung, konteks kepanjangan, salah urutan | M27, M32–M33 |
| Retrieval | chunking, embedding, indeks, rerank | recall@k, latensi kueri, umur indeks | indeks basi, dokumen beracun (prompt injection tidak langsung), embedding berganti tanpa reindeks | M28–M29, M43 |
| Model | menghasilkan teks atau panggilan tool | mutu eval, TTFT/TPOT, token per permintaan | penyedia mati, 429, model dipensiunkan, perilaku berubah, bug infrastruktur penyedia | M39, M44–M45 |
| Tool | aksi ke sistem luar (API, basis data, MCP) | laju error tool, latensi | argumen salah, efek samping ganda saat retry, izin berlebih | M31 |
| Penyimpanan | riwayat percakapan, cache, log, versi prompt | ukuran, retensi, laju hit cache | data pribadi tersimpan tanpa batas waktu, cache basi | M27, M43 |
| Pemantauan | jejak, metrik, eval daring, keluhan, peringatan | cakupan jejak, waktu deteksi insiden | tidak ada jejak saat dibutuhkan; pemantau ikut menjatuhkan sistem | M46 |

**Tiga insiden nyata (sumber primer, untuk lab 3D dan prosa).**
1. *Bug infrastruktur, bukan bobot* (Anthropic, postmortem 17 Sep 2025). Antara Agustus dan awal September 2025 tiga bug infrastruktur menurunkan mutu jawaban secara berselang. Sejak 5 Agustus sebagian permintaan Sonnet 4 salah dirutekan ke server untuk konteks 1 juta token (awalnya ±0,8% permintaan); perubahan load balancing 29 Agustus memperbesar dampaknya, dan karena routing "lengket", ±30% pengguna Claude Code yang aktif pada periode itu menerima setidaknya satu pesan yang salah rute. Kesalahan konfigurasi server TPU (25 Agustus) membuat token langka diberi peluang tinggi (misalnya karakter Thai atau Tionghoa di jawaban berbahasa Inggris), dan perubahan kode sampling memicu bug laten di compiler XLA:TPU (approximate top-k). Yang penting untuk modul ini adalah bagian "mengapa sulit dideteksi": evaluasi yang dijalankan tidak menangkap penurunan; kontrol privasi membatasi akses engineer ke percakapan; tim "terlalu bergantung pada evaluasi yang berderau". Perbaikan yang dinyatakan: evaluasi yang lebih peka, evaluasi berkelanjutan di sistem produksi sungguhan, dan alat debug umpan balik tanpa mengorbankan privasi.
2. *Pemantau yang menjatuhkan sistem* (OpenAI, write-up insiden 11 Des 2024). Pukul 15.12 PST layanan telemetri baru dipasang untuk mengumpulkan metrik control plane Kubernetes. Konfigurasinya membuat setiap node menjalankan operasi API Kubernetes yang mahal; API server kewalahan, dan karena DNS bergantung pada control plane, layanan tidak bisa saling menemukan. Semua layanan OpenAI terganggu 15.16–19.38 PST. Perubahan sudah diuji di klaster staging; dampaknya hanya muncul di klaster besar, dan cache DNS menunda gejala ±20 menit sehingga rollout sempat berlanjut. Rollback sulit karena alat untuk memperbaiki butuh control plane yang sedang tumbang.
3. *Dokumen beracun di retrieval*. Instruksi tersembunyi di dokumen yang diambil retrieval bisa membajak aplikasi (Greshake dkk. 2023, arXiv 2302.12173, "indirect prompt injection"). Pertahanannya milik M43; di modul ini cukup ditunjukkan bahwa kotak retrieval adalah pintu masuk serangan.

**Contoh hitungan (latensi satu permintaan).** Pada jejak contoh `[dijalankan]` (§4.2) total 4.530 ms: guardrail masuk 12 ms, retrieval 85 ms, panggilan model pertama 1.700 ms, tool 230 ms, panggilan model kedua 2.480 ms, guardrail keluar 15 ms. Waktu di model 4.180 ms (92,3%). Jadi untuk *latensi* model memang dominan, tetapi untuk *insiden* tidak: ketiga insiden di atas tidak berasal dari bobot model.

**Miskonsepsi wajib: "Kalau demo bagus, produknya tinggal dirilis."** Demo menguji satu jalur bahagia. Produk butuh: kumpulan uji dan gerbang (§2.3), jejak per permintaan (§2.4), anggaran (§2.5), rencana rilis dan rollback (§2.7), serta pagar keamanan (M43). OpenAI sendiri merilis pembaruan GPT-4o pada April 2025 dengan eval luring dan uji A/B yang "terlihat bagus", lalu menariknya kembali tiga hari kemudian (§2.7).

### 2.2 Gateway dan routing (`s-gateway-routing`)

**Definisi.** **Gateway LLM** (istilah milik modul ini) adalah lapisan di antara aplikasi dan penyedia model yang menyatukan API, memilih model (routing), mengulang dan mengalihkan panggilan yang gagal (retry, fallback), membatasi laju dan anggaran per kunci, menyimpan kunci API penyedia, serta mencatat setiap panggilan. Aplikasi cukup bicara dengan satu titik.

**Routing.** Tiga bentuk, dari yang paling sederhana:
1. *Aturan*: kelas tugas, panjang konteks, tenant. Contoh `gateway_mini.py`: tugas "berat" atau konteks > 6.000 token → model kuat; selain itu → model hemat.
2. *Kaskade*: coba model murah dulu, naik ke model mahal bila jawaban gagal pemeriksaan. FrugalGPT (Chen, Zaharia, Zou 2023, arXiv 2305.05176) melaporkan kaskade yang menyamai GPT-4 dengan penghematan biaya "up to 98%", atau +4% akurasi pada biaya sama (angka 2023, model dan harga 2023).
3. *Router terlatih*: classifier memilih model kuat atau lemah per permintaan. RouteLLM (Ong dkk. 2024, arXiv 2406.18665, dilatih dari data preferensi) melaporkan biaya turun "over 2 times in certain cases" tanpa menurunkan mutu.
Klaim penghematan selalu bergantung pada campuran permintaan dan selisih harga; ukur di data sendiri dengan gerbang §2.3.

**Retry, backoff, jitter.** Hanya error sementara yang diulang: timeout, 429, 5xx. Error permanen (400, konteks kepanjangan, konten ditolak) tidak diulang. Backoff eksponensial (200 ms, 400 ms, …) dengan jitter acak mencegah semua klien mengulang serentak. Retry memperbesar beban: dengan peluang gagal f per percobaan dan maksimal r ulangan, jumlah percobaan harapan
$$\mathbb{E}[\text{percobaan}]=\sum_{k=0}^{r} f^k=\frac{1-f^{r+1}}{1-f}.$$
Penurunan: percobaan ke-(k+1) terjadi hanya bila k percobaan sebelumnya gagal (peluang \(f^k\)); jumlahkan deret geometri. Angka: f = 0,02, r = 2 → 1,0204 (beban naik 2%); f = 0,5 → 1,75; saat penyedia mati total (f = 1) → r + 1 = 3, beban tiga kali lipat tepat ketika penyedia sedang sakit. Itulah **badai retry**; obatnya circuit breaker.

**Fallback dan ketersediaan.** Bila penyedia A tersedia 99,5% dan B 99,0% dan kegagalannya *independen*, rantai A → B tersedia \(1-(1-0{,}995)(1-0{,}990)=1-0{,}00005=99{,}995\%\): waktu mati per 30 hari turun dari 216 menit (A saja) menjadi ±2,2 menit. Asumsi independen sering salah (region cloud sama, gateway sama, pemasok GPU sama), jadi angka ini batas atas. Fallback juga mengubah perilaku: model B punya gaya, batas konteks, dan harga lain, sehingga fallback wajib ikut dievaluasi.

**Circuit breaker.** Tiga keadaan: *closed* (normal) → setelah 3 kegagalan beruntun → *open* (penyedia dilewati selama cooldown) → *half-open* (satu percobaan; sukses → closed, gagal → open lagi). Hasil `gateway_mini.py` `[dijalankan]`, 180 permintaan dalam tiga fase (normal, A mati, pulih), penyedia tiruan dengan timeout 8 detik:

| Fase | Sukses | Fallback | p50 | p95 | Biaya |
|---|---|---|---|---|---|
| normal | 60/60 | 0 | 0,77 dtk | 2,98 dtk | $0,3225 |
| A mati | 60/60 | 18 | 0,79 dtk | 11,00 dtk | $0,4533 |
| pulih | 60/60 | 4 | 0,81 dtk | 2,76 dtk | $0,4665 |

Dengan half-open naif (setelah cooldown penyedia dianggap pulih penuh dan butuh 3 kegagalan lagi untuk membuka), p95 fase "A mati" menjadi 27,40 dtk: setiap "percobaan pulih" menghabiskan tiga timeout. Pelajaran: fallback menjaga laju sukses, tetapi ekor latensi ditentukan oleh timeout dan desain breaker.

**Batas laju: token bucket.** Ember berkapasitas C token, diisi ulang r token per detik; tiap permintaan mengambil satu token. Laju rata-rata maksimal r, ledakan sesaat sampai C. `gateway_mini.py`: C = 20, r = 10 per detik.

**Streaming.** Setelah token pertama terkirim ke pengguna, fallback diam-diam tidak mungkin tanpa memulai ulang jawaban. Gateway biasanya hanya melakukan fallback sebelum chunk pertama.

**Alat gateway aktif per 24 Des 2026** (PyPI JSON dan GitHub API, dibuka 24 Des 2026):
- *LiteLLM* (`litellm` 1.115.0, rilis 2026-12-22, PyPI: MIT; GitHub API melaporkan NOASSERTION, berkas LICENSE tidak dibuka). Deskripsi repo GitHub per 24 Des 2026: "Rust core with Python SDK"; menurut ringkasan mesin pencari atas dokumentasinya (halaman dokumentasi tidak terbaca langsung), gateway Rust masih berlabel Beta dan opt-in. **Insiden rantai pasok**: advisori PyPA PYSEC-2026-2 (diubah 2026-03-24) menyatakan dua versi litellm di PyPI memuat malware pencuri kredensial setelah token API terekspos lewat dependensi Trivy yang dieksploitasi; pengguna yang memasang dan menjalankannya harus menganggap semua kredensial di lingkungan itu bocor. Advisori itu sendiri mendaftar versi terdampak 1.82.7 dan 1.82.8 (keduanya kini tidak ada di PyPI; 1.82.6 masih ada). Insiden kedua pada Oktober 2026 (1.107.0) baru dari sumber sekunder (lihat §15).
- *Portkey Gateway* (repo `Portkey-AI/gateway`, MIT).
- *Agent Router*, dulu Envoy AI Gateway: berganti nama dan pindah ke Agentic AI Foundation (±September 2026), lisensi Apache-2.0, repo kini `theagentrouter/agent-router` (GitHub API mengalihkan dari `envoyproxy/ai-gateway`).
- Helicone (gateway + observability) diakuisisi Mintlify, diumumkan 3 Mar 2026; produk berjalan dalam *maintenance mode* (pembaruan keamanan, perbaikan bug, model baru).

Pelajaran dari insiden LiteLLM: gateway memegang semua kunci API, jadi ia komponen paling sensitif. Sematkan versi dan hash paket, beri kunci dengan izin minimum, dan pisahkan kunci per lingkungan.

### 2.3 Evaluasi di CI (`s-evaluasi-di-ci`)

**Definisi.** **Gerbang regresi** (istilah milik modul ini) adalah langkah otomatis di pipeline CI yang menjalankan kumpulan uji pada versi kandidat (prompt, model, indeks, atau kode baru), membandingkannya dengan versi dasar, dan memutuskan apakah perubahan boleh lanjut. Dasar statistiknya (galat baku, Wilson, uji berpasangan, McNemar, ukuran sampel) milik M40 `s-statistik-eval`; di sini statistik itu dipakai untuk **keputusan**.

**Model data.** Dasar dan kandidat dijalankan pada n soal yang sama. Tiap soal jatuh ke salah satu dari empat sel: keduanya benar (\(p_{11}\)), hanya dasar benar (\(p_{10}\)), hanya kandidat benar (\(p_{01}\)), keduanya salah (\(p_{00}\)). Akurasi dasar \(p_B=p_{11}+p_{10}\), kandidat \(p_C=p_{11}+p_{01}\), selisih sejati \(\delta=p_C-p_B=p_{01}-p_{10}\), laju diskordan \(d=p_{10}+p_{01}\).

**Penurunan galat baku selisih.** Untuk soal i definisikan \(X_i=+1\) (hanya kandidat benar), \(-1\) (hanya dasar benar), 0 (lainnya). Maka \(\mathbb{E}[X]=p_{01}-p_{10}=\delta\) dan \(\mathbb{E}[X^2]=p_{01}+p_{10}=d\), sehingga \(\mathrm{Var}(X)=d-\delta^2\). Selisih teramati \(\hat\delta=\bar X=(c-b)/n\) dengan b = jumlah "hanya dasar benar" dan c = "hanya kandidat benar", sehingga
$$\mathrm{SE}_{\text{pasangan}}=\sqrt{\frac{d-\delta^2}{n}}\approx\sqrt{\frac{d}{n}}.$$
Bila dua run *tidak* berpasangan (soal berbeda atau tidak dicocokkan), \(\mathrm{SE}_{\text{tak berpasangan}}=\sqrt{2p(1-p)/n}\) untuk p yang mirip. Pasangan menang besar karena dua versi biasanya sepakat pada sebagian besar soal (d kecil).

**Penurunan terkecil yang bisa dideteksi.** Gerbang menandai regresi bila \(\hat\delta+1{,}96\,\mathrm{SE}<0\). *Ambang signifikan* (selisih teramati minimal agar tertandai) = \(1{,}96\,\mathrm{SE}\). *MDE pada power 80%* (penurunan sejati yang tertangkap 80% kali) = \((1{,}96+0{,}8416)\,\mathrm{SE}=2{,}8016\,\mathrm{SE}\). Tabel `[dijalankan]` (poin persentase):

| n | p | ambang tak berpasangan | MDE80 tak berpasangan | ambang berpasangan d = 0,10 | MDE80 berpasangan d = 0,10 |
|---|---|---|---|---|---|
| 50 | 0,8 | 15,68 | 22,41 | 8,77 | 12,53 |
| 100 | 0,8 | 11,09 | 15,85 | 6,20 | 8,86 |
| 200 | 0,8 | 7,84 | 11,21 | 4,38 | 6,26 |
| 500 | 0,8 | 4,96 | 7,09 | 2,77 | 3,96 |
| 1.000 | 0,8 | 3,51 | 5,01 | 1,96 | 2,80 |
| 2.000 | 0,8 | 2,48 | 3,54 | 1,39 | 1,98 |

Untuk p = 0,7 dan 0,9 lihat sidecar `mde`. Cara membaca: dengan 200 soal berpasangan, penurunan sejati 3 poin hampir pasti lolos tanpa tertandai.

**Empat aturan gerbang** (n soal, b dan c seperti di atas, \(\hat\delta=(c-b)/n\), SE berpasangan dari data dengan pembagi n − 1, z = 1,959964):
- *naif*: GAGAL bila \(c<b\) (skor kandidat lebih rendah, sekecil apa pun).
- *toleransi*: GAGAL bila \(\hat\delta<-\tau\), misalnya τ = 0,02.
- *bukti regresi*: GAGAL bila batas atas CI 95% < 0.
- *non-inferioritas*: LOLOS hanya bila batas bawah CI > −m (m = margin, misalnya 0,03).

Peluang GAGAL eksak (enumerasi distribusi b dan c), n = 200, \(p_B\) = 0,80, d = 0,10 `[dijalankan]`:

| δ sejati | naif | toleransi 0,02 | bukti regresi | non-inferioritas 0,03 |
|---|---|---|---|---|
| +0,02 | 0,1554 | 0,0274 | 0,0023 | 0,3738 |
| 0 | **0,4552** | 0,1559 | **0,0260** | 0,7157 |
| −0,03 | 0,8935 | 0,6299 | **0,2740** | 0,9691 |
| −0,05 | 0,9863 | 0,8959 | 0,6374 | 0,9970 |

Baca kolom per kolom. Gerbang naif gagal 45,5% kali walaupun kandidat sama baiknya: lempar koin. Gerbang "bukti regresi" jarang gagal palsu (2,6%), tetapi meloloskan penurunan 3 poin 72,6% kali. Non-inferioritas melindungi dari regresi, tetapi dengan 200 soal ia menolak kandidat yang setara 71,6% kali. **Tidak ada aturan yang bisa menutupi n yang terlalu kecil.**

**Peluang gagal palsu yang menumpuk.** Bila gerbang dengan peluang gagal palsu α dijalankan k kali (k pull request), peluang setidaknya satu gagal palsu adalah \(1-(1-\alpha)^k\): α = 0,05 → k = 10: 40,1%; k = 20: 64,2%; k = 52: 93,1%. Gerbang naif (α = 0,4552 pada contoh di atas) pada 20 PR: 99,9995%. Tim yang melihat gerbang "merah acak" belajar mengabaikannya; itulah inti lab.

**Gerbang tiga hasil (rekomendasi).** GAGAL bila batas atas < 0 (ada bukti kandidat lebih buruk); LOLOS bila batas bawah > −m (cukup bukti kandidat tidak lebih buruk dari toleransi); selain itu **RAGU**: data tidak cukup, tambah soal atau minta tinjauan manusia, tetapi jangan meloloskan diam-diam. Bila CI seluruhnya di antara −m dan 0 (kandidat terbukti sedikit lebih buruk), aturan ini memilih GAGAL karena memeriksa batas atas lebih dulu; tim boleh memilih sebaliknya asal tertulis. Peluang eksak (\(p_B\) = 0,80, d = 0,10, m = 0,03):

| n | δ | GAGAL | RAGU | LOLOS |
|---|---|---|---|---|
| 200 | 0 | 0,0260 | 0,6897 | 0,2843 |
| 200 | −0,03 | 0,2740 | 0,6951 | 0,0309 |
| 1.000 | 0 | 0,0252 | 0,1238 | 0,8510 |
| 1.000 | −0,03 | 0,8593 | 0,1135 | 0,0272 |
| 2.000 | 0 | 0,0252 | 0,0000 | 0,9748 |

Kapan RAGU hilang? Lebar CI \(2z\sqrt{d/n}\) harus lebih kecil dari m, sehingga \(n^*=4z^2d/m^2=4\cdot1{,}959964^2\cdot0{,}10/0{,}03^2\approx1.707\). Di atas ±1.700 soal berpasangan, CI tidak bisa memuat −0,03 dan 0 sekaligus.

**Contoh nyata pada model mini** `[dijalankan]` (prototipe `test_eval_gate.py`, 78 soal pilihan ganda Bahasa Mini v1 yang sama dengan M40; dasar = 3-gram pada `corpus(20000, 1)`, 31/78 benar):

| Kandidat | Benar | b | c | Selisih | CI 95% | Keputusan tiga hasil |
|---|---|---|---|---|---|---|
| 3-gram, korpus seed 3 | 33/78 | 0 | 2 | +0,0256 | [−0,0097; +0,0609] | LOLOS |
| 2-gram | 24/78 | 7 | 0 | −0,0897 | [−0,1536; −0,0259] | GAGAL |
| 1-gram | 31/78 | 21 | 21 | 0,0000 | [−0,1639; +0,1639] | RAGU |
| 3-gram "bug pemotongan" (3 token terakhir tiap kalimat training dibuang) | 15/78 | 26 | 10 | −0,2051 | [−0,3498; −0,0605] | GAGAL |

Baris 1-gram adalah "aha": akurasinya sama persis dengan dasar, tetapi 42 dari 78 soal berganti benar/salah. Gerbang "bukti regresi" akan meloloskannya; gerbang tiga hasil berkata "belum tahu".

**Evaluasi berderau.** Sumber derau di luar jumlah soal: sampling (dan API frontier per Des 2026 menolak atau mengabaikan `temperature`, lihat FACTS §4, jadi determinisme tidak bisa dipaksa), juri model yang tidak konsisten, dan infrastruktur penyedia. Obatnya: ulang K kali per soal dan rata-ratakan (varians bersyarat turun σ²/K; M40), tetapkan juri dan rubrik (bila juri diganti, ukur ulang kesepakatannya dengan label manusia, seperti dianjurkan halaman deprecations OpenAI), dan simpan keluaran mentah agar bisa dinilai ulang.

**Siklus evaluasi (G2).** *Luring*: set emas dan uji unit sebelum merge. *CI*: gerbang di setiap perubahan prompt, model, indeks, atau kode orkestrasi; suite besar tiap malam. *Daring*: sampel lalu lintas produksi dinilai juri atau heuristik, umpan balik pengguna, keluhan, uji A/B. Kasus yang gagal di produksi masuk lagi ke set luring; putaran ini disebut **data flywheel** (Yan dkk., "What We've Learned From A Year of Building with LLMs", 8 Jun 2024): eval dan umpan balik manusia menghasilkan data berlabel yang memperbaiki versi berikutnya.

**Miskonsepsi wajib: "Evaluasi cukup sekali sebelum rilis."** Model vendor bisa berubah (Chen, Zaharia, Zou 2023, arXiv 2307.09009: GPT-4 versi Maret 2023 mengenali bilangan prima 84%, versi Juni 2023 51%), dipensiunkan (§2.7), atau terganggu bug infrastruktur penyedia (§2.1). Anthropic menyimpulkan perlunya evaluasi berkelanjutan "on true production systems".

### 2.4 Observability (`s-observability-llm`)

**Definisi.** **Observability LLM** (istilah milik modul ini): kemampuan menjawab "apa yang terjadi pada permintaan ini dan mengapa" dari data yang dicatat, mencakup jejak, metrik (latensi, token, biaya, error), log, dan sinyal mutu (skor eval daring, umpan balik, keluhan). **Tracing**: mencatat satu permintaan sebagai pohon *span*; tiap span punya `trace_id` bersama, `span_id`, induk, waktu mulai dan selesai, atribut, event, dan status.

**Konvensi OpenTelemetry GenAI per 24 Des 2026** (dibaca langsung dari repo):
- Konvensi GenAI dipisah dari repo induk ke `open-telemetry/semantic-conventions-genai` (repo dibuat 2026-05-05; rilis pertama v0.1.0 pada 2026-11-21; lisensi Apache-2.0). Status semua dokumen: **Development**. Schema URL: `https://opentelemetry.io/schemas/semconv-genai-dev/X.Y.Z-dev`.
- Span inferensi `gen_ai.client.inference`: nama span `{gen_ai.operation.name} {gen_ai.request.model}` (misalnya `chat model-kuat`), kind CLIENT, mencakup retry otomatis sampai respons selesai. Atribut *Required*: `gen_ai.operation.name`, `gen_ai.provider.name`. *Conditionally required*: `error.type` (bila gagal), `gen_ai.request.model`, `gen_ai.conversation.id`, `gen_ai.prompt.name` dan `gen_ai.prompt.version` (bila memakai templat prompt bernama), dan lain-lain. *Recommended*: `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_write.input_tokens`, `gen_ai.usage.reasoning.output_tokens`, `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `gen_ai.response.time_to_first_chunk` (detik), `gen_ai.response.cached`.
- Span tool `execute_tool {gen_ai.tool.name}` (INTERNAL); span agent `invoke_agent {gen_ai.agent.name}` (INTERNAL); span retrieval bernama `retrieval`.
- Nilai `gen_ai.operation.name` di paket Python terpasang: `chat`, `generate_content`, `text_completion`, `embeddings`, `retrieval`, `create_agent`, `invoke_agent`, `execute_tool`, `invoke_workflow`.
- Metrik klien: `gen_ai.client.inference.duration`, `.time_to_first_chunk`, `.time_per_output_chunk`, `.usage.input_tokens`, `.usage.output_tokens`, `.usage.reasoning.output_tokens`, `.usage.cache_read.input_tokens`, `.usage.cache_write.input_tokens` (konsisten dengan FACTS dari R39). Dokumen `client-inference.md` yang sama juga mendaftar `gen_ai.client.inference.operation.input_tokens` dan `.operation.output_tokens` (token per operasi inferensi); bedanya dengan `.usage.*` belum dibaca rinci, jadi jangan diajarkan tanpa membaca halaman registrinya.
- **Konten (prompt, jawaban, argumen tool, dokumen retrieval) tidak dicatat secara default.** Instrumentasi wajib menyediakan opsi opt-in; bila lewat variabel lingkungan namanya `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` dengan nilai `NO_CONTENT` (default), `SPAN_ONLY`, `EVENT_ONLY`, `SPAN_AND_EVENT`. Untuk produksi dianjurkan menyimpan konten di penyimpanan terpisah dan mencatat referensinya (atribut `…_ref`).

**Apa yang dicatat per permintaan** (aturan praktis, dirangkum dari konvensi di atas dan Huyen 2024 bagian Observability): ID jejak; versi prompt, ID model, versi indeks, versi kode; token masuk, keluar, cache, reasoning; biaya; TTFT dan durasi total (definisi milik M39); keputusan guardrail; jumlah retry dan fallback; error dengan `error.type`; skor eval daring bila disampel; umpan balik pengguna yang ditautkan ke ID jejak. Yang **dipantau** sebagai deret waktu: laju error per penyedia, latensi p50/p95, biaya per fitur dan per hari, laju 👎 dan keluhan, skor eval daring, laju penolakan guardrail.

**Privasi log.** Log percakapan adalah data pribadi. Default tidak mencatat konten, samarkan email dan nomor telepon sebelum disimpan (contoh `redact()` di `jejak_contoh.py`), batasi retensi dan akses. Ada ketegangan nyata: postmortem Anthropic 2025 mencatat kontrol privasi memperlambat investigasi. Kerangka hukum (UU PDP dan regulasi lain) milik M43.

**Alat observability dan evaluasi aktif per 24 Des 2026** (versi dan lisensi dari PyPI JSON; status kepemilikan dari pengumuman primer):

| Alat | Versi (tanggal) | Lisensi | Catatan kepemilikan/status |
|---|---|---|---|
| Langfuse (SDK `langfuse`) | 5.3.0 (2026-12-02) | MIT | diakuisisi ClickHouse (diumumkan 16 Jan 2026); blog Langfuse: tetap open source dan self-hostable, "no planned changes to licensing" |
| Arize Phoenix (`arize-phoenix`) | 23.3.0 (2026-12-23); 23.0.0 baru 2026-12-11 | Elastic-2.0 | source-available, bukan lisensi OSI; major sering naik, wajib pin |
| OpenLLMetry (`traceloop-sdk`) | 0.64.2 (2026-12-22) | Apache-2.0 | Traceloop bergabung dengan ServiceNow (Maret 2026); "OpenLLMetry will remain open-source" |
| OpenInference (`openinference-semantic-conventions`) | 0.1.48 (2026-12-03) | Apache-2.0 | konvensi instrumentasi Arize, berbasis OpenTelemetry |
| MLflow | 3.19.0 (2026-12-21) | Apache-2.0 | tracing dan evaluasi GenAI |
| Opik (Comet) | 2.5.16 (2026-12-24) | Apache-2.0 | — |
| LangSmith SDK | 0.18.3 (2026-12-23) | MIT (SDK) | platformnya layanan tertutup |
| W&B Weave | 0.54.1 (2026-11-05) | Apache-2.0 (SDK) | — |
| Logfire (Pydantic) | 6.3.0 (2026-12-19) | MIT (SDK) | — |
| Helicone | — | Apache-2.0 (paket lama) | Mintlify, 3 Mar 2026: maintenance mode |
| Humanloop | — | — | platform ditutup 8 Sep 2025 setelah tim bergabung dengan Anthropic |
| promptfoo (eval + red teaming) | npm 0.128.0 (pramuka S3); repo MIT | MIT | OpenAI mengumumkan akuisisi 9 Mar 2026; "continue building the open-source project" |
| Inspect AI | 0.3.298 (2026-12-16) | MIT | UK AISI |
| DeepEval | 4.3.7 (2026-12-01) | Apache-2.0 | — |
| `opentelemetry-util-genai` | 1.4b0 (2026-12-16) | Apache-2.0 | utilitas instrumentasi GenAI resmi OTel (beta) |

Pola yang perlu disadari pembaca: dalam 2025–2026 banyak alat observability berpindah pemilik. Instrumentasi berbasis OpenTelemetry membuat aplikasi bisa pindah backend tanpa menulis ulang kode pencatatan.

### 2.5 Kontrol biaya (`s-kontrol-biaya`)

**Rumus.** Biaya per permintaan \(c=\big[(T_{in}-T_{cache})\,P_{in}+T_{cache}\,P_{in}\,\rho+T_{out}\,P_{out}\big]/10^6\) dengan harga P per 1 juta token dan ρ pengali baca cache. Anggaran bulanan \(B=V\cdot c\). Dengan routing (fraksi r ke model hemat, dan fraksi e dari yang ke model hemat dieskalasi ke model kuat, membayar keduanya):
$$c_{\text{routing}}=r\,c_{\text{hemat}}+(1-r)\,c_{\text{kuat}}+r\,e\,c_{\text{kuat}}.$$
Satuan yang bermakna adalah biaya per tugas *berhasil* (milik M45); di sini fokusnya anggaran dan peringatan.

**Contoh angka** `[dijalankan]`, harga daftar Anthropic 24 Des 2026 dari FACTS (Opus 5.6 $4/$20, Sonnet 5.6 $2/$10, Haiku 5.5 $0,10/$0,50 per 1 juta token; baca cache Opus 0,05×, Haiku 0,1×). V = 1.000.000 permintaan/bulan, 3.000 token masuk, 500 token keluar:

| Skenario | Biaya per permintaan | Bulanan |
|---|---|---|
| Semua Opus 5.6 | $0,022000 | $22.000 |
| Semua Sonnet 5.6 | $0,011000 | $11.000 |
| Semua Haiku 5.5 | $0,000550 | $550 |
| Routing 70% Haiku, eskalasi 10% | $0,008525 | $8.525 (−61,2% dari Opus) |
| Opus + cache prefiks 2.000 token | $0,014400 | $14.400 |
| Routing + cache | $0,005587 | $5.587 |
| Opus, batas keluaran 300 token | $0,018000 | $18.000 |
| Opus via Batch (−50%) | — | $11.000 |

Asumsi: biaya tulis cache (1,25× untuk TTL 5 menit) diabaikan karena prefiks dipakai ulang ribuan kali; routing dianggap tidak menurunkan mutu (harus dibuktikan dengan gerbang §2.3); Batch hanya untuk pekerjaan yang tidak interaktif.

**Tuas penghematan** (urut dari yang biasanya paling aman): cache prefiks (M27, M39) → batas `max_tokens` dan format keluaran ringkas → pemangkasan konteks dan riwayat (M27) → routing dan kaskade (§2.2) → Batch untuk pekerjaan luring → model lebih kecil atau distilasi (M38). Setiap tuas yang mengubah keluaran wajib lewat gerbang regresi.

**Anggaran dan peringatan** (aturan praktis): proyeksi akhir bulan = belanja sampai hari ini ÷ hari berjalan × jumlah hari; peringatan pada 50%, 80%, 100% anggaran; batas keras per kunci API di gateway; atribusi biaya per fitur lewat atribut di jejak (`gen_ai.usage.*` + nama fitur). Contoh kegagalan yang dicegah: loop agent tanpa batas langkah, retry tanpa breaker (§2.2), prompt yang tumbuh karena riwayat tidak dipangkas.

### 2.6 Keputusan adaptasi: prompt → RAG → fine-tuning → agent (`s-keputusan-adaptasi`)

**Intuisi.** Setiap anak tangga menambah kemampuan sekaligus biaya, latensi, dan hal yang bisa rusak. Yan dkk. (2024) memberi aturan praktis: tiap tingkat kecanggihan biasanya butuh setidaknya satu orde besaran lebih banyak usaha daripada tingkat sebelumnya. Anthropic ("Building effective agents", 19 Des 2024) menganjurkan "finding the simplest solution possible, and only increasing complexity when needed", termasuk kemungkinan tidak membangun sistem agentic sama sekali.

**Tangga (G4).**

| Anak tangga | Menyelesaikan | Tidak menyelesaikan | Biaya tambahan | Modul |
|---|---|---|---|---|
| 0. Prompt (instruksi, contoh, keluaran terstruktur) | format, nada, tugas yang sudah dikuasai model | pengetahuan yang tidak ada di bobot | hampir nol; token prompt | M27, M26 |
| 1. RAG | pengetahuan pribadi atau baru, sitasi | gaya konsisten pada volume besar, aksi | indeks, embedding, latensi retrieval, risiko dokumen beracun | M28–M29 |
| 2. Fine-tuning (SFT, LoRA, preferensi) | gaya/format sangat konsisten, model kecil yang lebih murah dan cepat untuk tugas sempit | fakta yang sering berubah | data berlabel, pipeline training, eval ulang tiap versi dasar | M22–M24, M38 |
| 3. Agent (tool + loop) | tindakan di sistem lain, tugas banyak langkah yang jalurnya tidak pasti | apa pun yang bisa diselesaikan satu panggilan | latensi, biaya berlipat, izin dan keamanan tool | M31–M33 |

**Kriteria naik tangga** (dipakai `lab-pohon-keputusan`): (1) butuh pengetahuan pribadi/baru → RAG; (2) butuh tindakan atau beberapa tool → agent (atau workflow tetap bila langkahnya pasti); (3) gaya atau format gagal walau prompt sudah dioptimalkan dan volumenya tinggi → fine-tuning; (4) volume tinggi dan anggaran ketat → routing, cache, atau model kecil hasil fine-tuning/distilasi; (5) latensi ketat → hindari loop agent, pakai model kecil dan cache.

**Alasan berhenti:** target mutu tercapai (gerbang §2.3 LOLOS dengan margin); anak tangga berikutnya lebih mahal daripada nilai tambahnya; data berlabel tidak cukup untuk fine-tuning; risiko izin tool tidak sepadan.

**Kenyataan Desember 2026 (FACTS, dari R23):** fine-tuning lewat API vendor besar tidak tersedia untuk model terbaru. OpenAI menutup self-serve fine-tuning pada 15 Des 2026; Google masih menyediakan supervised tuning untuk Gemini 2.5 dan 3.x Flash/Flash-Lite tetapi tidak untuk Gemini 4; Anthropic hanya Claude 3 Haiku lewat Bedrock. Fine-tuning praktis berarti model terbuka (self-host atau API LoRA terkelola).

**Miskonsepsi wajib: "Fine-tuning adalah langkah pertama untuk meningkatkan mutu."** Fine-tuning tidak bisa diandalkan untuk menanam fakta yang sering berubah (RAG lebih tepat), mahal untuk diiterasi, tetap membutuhkan eval yang sama, dan untuk model frontier per Des 2026 umumnya tidak tersedia. Mulai dari prompt dan eval; naik hanya bila gerbang membuktikan anak tangga sebelumnya tidak cukup.

### 2.7 Rilis dan rollback (`s-rilis-rollback`)

**Definisi.**
- **Versi prompt**: prompt diperlakukan sebagai artefak rilis yang tidak bisa diubah, dengan nama, nomor versi, hash isi, model dan parameter yang dipasangkan, serta catatan perubahan. Versi ini ikut dicatat di jejak (atribut `gen_ai.prompt.name` dan `gen_ai.prompt.version` di konvensi OTel).
- **Rilis bertahap**: perubahan dibuka ke sebagian kecil lalu lintas dulu (shadow → kanari 1–5% → 25% → 50% → 100%) sambil membandingkan metrik dengan kelompok kontrol.
- **Rollback**: kembali ke versi terakhir yang baik. Untuk prompt dan konfigurasi cukup memindahkan penunjuk (feature flag atau alias) dalam hitungan detik; untuk model yang di-host sendiri berarti menyajikan ulang bobot lama. Pemicu rollback ditulis **sebelum** rilis (laju error, latensi p95, laju keluhan, skor eval daring).

**Shadow.** Lalu lintas nyata digandakan ke versi kandidat tanpa ditampilkan ke pengguna; berguna untuk biaya, latensi, dan error, tetapi tidak menghasilkan umpan balik pengguna. Yan dkk. (2024) menganjurkan menyematkan versi model di produksi dan memelihara *shadow pipeline* dengan versi model terbaru.

**Ukuran kanari untuk mendeteksi kenaikan laju keluhan dari a ke b.** Uji dua proporsi satu sisi (α = 0,05, power 80%). Dengan kontrol berukuran \(n_c=k\,n_t\) dan \(\bar p=(b+k a)/(1+k)\):
$$n_t=\frac{\Big(z_{1-\alpha}\sqrt{\bar p(1-\bar p)(1+1/k)}+z_{1-\beta}\sqrt{b(1-b)+a(1-a)/k}\Big)^2}{(b-a)^2}.$$
Penurunan: di bawah H0 selisih proporsi \(\hat p_t-\hat p_c\) berdistribusi kira-kira normal dengan varians \(\bar p(1-\bar p)(1/n_t+1/n_c)\); di bawah H1 variansnya \(b(1-b)/n_t+a(1-a)/n_c\). Syarat "tertangkap dengan power 1 − β" memberi \(b-a=z_{1-\alpha}\sigma_0+z_{1-\beta}\sigma_1\); ganti \(n_c=k n_t\) lalu selesaikan untuk \(n_t\). Untuk k = 1 rumusnya menjadi rumus lengan sama yang biasa. Angka `[dijalankan]`:

| a → b | n per lengan (sama, 1 sisi) | n per lengan (2 sisi) | kanari 5% (k = 19) | kanari 1% (k = 99) |
|---|---|---|---|---|
| 0,5% → 1,0% | 3.681 | 4.673 | 1.711 | 1.619 |
| 1,0% → 1,5% | 6.105 | 7.750 | 3.005 | 2.864 |
| 2,0% → 3,0% | 3.013 | 3.826 | 1.485 | 1.415 |
| 1,0% → 1,2% | 33.629 | 42.693 | 17.210 | 16.471 |
| 5,0% → 6,0% | 6.426 | 8.158 | 3.293 | 3.152 |

Dengan 100.000 permintaan per hari, kanari 5% mengumpulkan 1.711 permintaan dalam 0,34 hari, kanari 1% butuh 1,62 hari (kasus 0,5% → 1,0%). Kenaikan kecil (1,0% → 1,2%) butuh 17.210 permintaan kanari: 3,4 hari pada kanari 5%. Kanari yang lebih kecil lebih aman tetapi lebih lambat memberi jawaban.

**Aturan tiga.** Bila n permintaan kanari tidak menghasilkan satu keluhan pun, batas atas 95% laju keluhan adalah \(1-0{,}05^{1/n}\approx 3/n\): n = 300 → ±1,0%; n = 1.000 → ±0,3%. Penurunan: \(P(0\text{ kejadian})=(1-p)^n=0{,}05\) → \(p=1-0{,}05^{1/n}\approx -\ln 0{,}05/n=2{,}996/n\). "Nol keluhan" pada kanari kecil bukan bukti aman.

**Studi kasus rollback (OpenAI, "Expanding on what we missed with sycophancy", 2 Mei 2025).** Pembaruan GPT-4o di ChatGPT dirilis Kamis 24 April sampai Jumat 25 April 2025 dan membuat model jauh lebih menjilat. Eval luring (termasuk eval perilaku) dan uji A/B kecil "looked good"; beberapa penguji ahli merasa ada yang janggal, tetapi tidak ada eval deployment khusus untuk sikap menjilat. Minggu malam system prompt ditambal sebagai mitigasi; Senin 28 April dimulai rollback penuh ke versi sebelumnya, yang memakan ±24 jam demi menjaga stabilitas. Komitmen sesudahnya: masalah perilaku diperlakukan sebagai penghambat peluncuran, fase "alpha" opt-in, dan spot check lebih dihargai. Pelajaran untuk modul: metrik agregat (👍, preferensi) bisa salah arah; rencana rollback harus ada sebelum rilis.

**Perubahan dan penghentian model di sisi vendor (halaman resmi, dibuka 24 Des 2026).**
- *Anthropic*: sejak generasi Claude 4.6, ID model berformat tanpa tanggal `claude-{name}-{major}[-{minor}]`, dan "each Claude model ID identifies a pinned version": model di balik sebuah ID tidak berubah selama ID itu hidup (jaminan ini tidak berlaku untuk alias kemudahan pada sebagian model lama). Status: Active → Legacy → Deprecated → Retired; untuk model yang dirilis publik Anthropic memberi pemberitahuan **minimal 60 hari** sebelum pensiun. Contoh: `claude-opus-4-5-20251101` diumumkan deprecated 23 Nov 2026, pensiun 22 Jan 2027 (tepat 60 hari); `claude-sonnet-4-5-20250929` deprecated 30 Sep 2026, pensiun 30 Nov 2026. Halaman yang sama menautkan komitmen pelestarian bobot model jangka panjang.
- *OpenAI*: masa pemberitahuan minimal 6 bulan untuk model GA, 3 bulan untuk varian khusus dan model gambar, dan bisa sangat singkat (misalnya 2 minggu) untuk model `preview`. Anjuran resmi: di CI, ambil setiap model dengan ID persisnya dan periksa field `shutdown_date`; `model_not_found` saja belum membuktikan model pensiun; bandingkan mutu, latensi, dan biaya per tugas berhasil sebelum memindahkan lalu lintas; bila grader diganti, ukur kesepakatannya dengan label manusia. Contoh terjadwal: `tts-1` dimatikan 6 Jan 2027 (pemberitahuan 1 Okt 2026).
- *Google Gemini*: halaman deprecations menyatakan tanggal yang tercantum adalah tanggal paling awal dan tanggal pasti dikomunikasikan "with advance notice", tanpa angka masa pemberitahuan. `gemini-4-argon` sudah deprecated dan dialihkan ke Carbon (FACTS).

**Praktik** (aturan praktis dari sumber di atas): sematkan ID model persis; simpan keluaran, waktu, dan biaya versi lama sebagai baseline sebelum model pensiun; jalankan gerbang regresi untuk setiap penggantian model; pasang pemeriksaan tanggal pensiun di CI; jangan memakai model `preview` untuk beban kritis.

### 2.8 Karier (`s-karier`)

**Sumber.** Papan lowongan publik dibaca lewat API pada 24 Des 2026: Anthropic (Greenhouse) 736 entri lowongan dengan 694 judul unik, OpenAI (Ashby) 885 entri dengan 832 judul unik (satu judul bisa muncul beberapa kali, misalnya per lokasi). Hitungan judul unik yang memuat kata kunci: Anthropic "Applied AI" 51, "Research Engineer" 36, "Safeguards" 31, "Research Scientist" 16, "Inference" 8, "Eval" 8, "Pretraining" 6, "Alignment" 5, "Interpretability" 3; OpenAI "Applied AI" 64, "Forward Deployed" 41, "Research Engineer" 18, "Research Scientist" 15, "Alignment" 9. Hitungan ini potret satu hari dan judul tidak sama dengan taksonomi peran. Angka gaji sengaja tidak dikutip.

| Peran | Pekerjaan | Keterampilan (kutipan lowongan bila ada) | Modul kursus |
|---|---|---|---|
| Peneliti (research scientist) | merumuskan pertanyaan, merancang eksperimen, menulis | "strong track record of scientific research (in any field)"; "comfortable with messy experimental science"; menulis hasil "even when they're null" (Research Scientist, Interpretability, Anthropic) | M13–M25, M40–M42, §2.9 |
| Research engineer | membangun infrastruktur training dan eksperimen | "highly proficient in at least one programming language … and productive with Python"; "no research experience is required" (Research Engineer, Interpretability, Anthropic) | M13, M16–M20, M22–M24 |
| Applied / AI engineer | membangun produk di atas model, bekerja dengan pelanggan | "Comfortable with Python"; arsitektur cloud; "Familiarity with common LLM frameworks and tools" (Applied AI Architect, Anthropic) | M26–M33, M45–M46 |
| Infra inferensi | serving, batching, kernel, kapasitas | judul: "Software Engineer, Inference", "Inference Infrastructure", "Cloud Inference" (Anthropic) | M17, M38–M39 |
| Evaluasi | merancang dan menganalisis eval | "Care deeply about measurement quality, thinking twice before trusting a number" (Research Engineer, Post-Training Model Evaluations, Anthropic) | M40, M46 |
| Interpretability | membedah mekanisme internal | lihat dua baris pertama; pada hari itu hanya 3 judul lowongan Anthropic yang memuat kata "Interpretability" (jumlah lowongan bukan ukuran tim) | M41–M42 |
| Keselamatan | safeguards, alignment, red teaming, kebijakan | judul "Safeguards …", "Alignment …", "Cyber Evaluations Engineer" | M30, M43 |

**Miskonsepsi wajib: "Menjadi peneliti berarti harus punya ribuan GPU."** Banyak pertanyaan riset bisa dijawab di model kecil: model 260 ribu parameter dan GPT-2 small (124M) dengan SAE publik di M41–M42; jalur reproduksi resmi MLRC 2026 di NeurIPS menerima hasil reproduksi parsial dan kegagalan mereproduksi. Angka publik bertanggal (R13): llm.c melatih GPT-2 124M dalam ±90 menit seharga ±$20 (2024-05-28); "time to GPT-2" nanochat turun dari 3,04 ke 1,65 jam di 8×H100 (Jan–Mar 2026, ±$48). Lowongan research engineer interpretability Anthropic bahkan menulis "no research experience is required".

### 2.9 Meneliti (`s-meneliti`)

**Membaca.** Keshav, "How to Read a Paper" (ACM SIGCOMM CCR vol. 37 no. 3, Juli 2007): tiga lintasan; lintasan pertama memberi gambaran umum, kedua menangkap isi tanpa detail ("should take up to an hour"), ketiga memahami secara mendalam.

**Mereproduksi.** **Reproduksi paper** (istilah milik modul ini): menjalankan ulang klaim sebuah paper, dari kode rilis atau dari deskripsinya, untuk memeriksa apakah angka dan kesimpulannya bertahan, lalu melaporkan hasilnya apa adanya. Langkah praktis mengikuti Karpathy, "A Recipe for Training Neural Networks" (25 Apr 2019): kenali data → kerangka training/evaluasi ujung ke ujung dengan baseline bodoh → overfit → regularisasi → tuning → peras sisa performa. Laporkan varians: Henderson dkk. 2018 (non-determinisme lingkungan dan varians metode membuat hasil deep RL sulit ditafsirkan tanpa metrik signifikansi), Bouthillier dkk. 2021 (sumber varians benchmark ML), Dodge dkk. 2019 ("Show Your Work": laporkan anggaran tuning dan performa validasi harapan).

**Menyumbang.** Schulman, "An Opinionated Guide to ML Research" (2020; ditulis Des 2017 untuk OpenAI Fellows): memilih masalah (taste; idea-driven vs goal-driven), kemajuan berkelanjutan (catatan harian yang ditinjau; kapan pindah masalah). Lipton & Steinhardt 2018 ("Troubling Trends in ML Scholarship", ICML 2018 Debates) mendaftar kebiasaan buruk yang harus dihindari, termasuk gagal mengidentifikasi sumber perbaikan (tanpa ablation) dan mencampur penjelasan dengan spekulasi.

**Siklus riset kecil (G6):** pertanyaan sempit yang bisa dijawab → baseline yang adil (disetel dengan usaha setara) → eksperimen terkecil yang bisa membantah → ablation satu faktor per waktu → ulang dengan beberapa seed dan laporkan interval → tulis, termasuk hasil negatif dan batasan → rilis kode dan data.

**Standar pelaporan.** NeurIPS Paper Checklist (halaman resmi, dibaca 24 Des 2026) memuat antara lain Claims, Limitations, Experimental Result Reproducibility, Open Access to Data and Code, Experimental Setting/Details, Experiment Statistical Significance (error bar, CI, atau uji signifikansi untuk klaim utama), Experiments Compute Resources, Licenses, dan Assets. NeurIPS 2026 bermitra dengan MLRC: makalah reproduksi harus diterima dulu di TMLR (jendela 20 Jun 2025 – 30 Sep 2026) dan menerima "positive confirmations of prior results, partial replications, and failures to reproduce". Pineau dkk. (laporan program reproduksibilitas NeurIPS 2019, arXiv 2003.12206) adalah latar belakang checklist ini.

**Catatan alat.** Papers with Code dilaporkan berhenti beroperasi pada akhir Juli 2025 dan domainnya dialihkan ke Trending Papers Hugging Face (sumber sekunder; lihat §15).

### 2.10 Capstone (`s-capstone`)

**Rubrik capstone** (istilah milik modul ini): daftar kriteria penilaian berbobot dengan deskripsi tingkat (misalnya 1–4) dan bukti yang harus diserahkan untuk tiap kriteria, sehingga pembaca bisa menilai pekerjaannya sendiri secara jujur. Tiga pilihan (rincian lengkap, tahapan, dan rubrik di §11.2 sebagai rancangan `project/capstone/README.md`):
- **A. GPT mini Bahasa Indonesia** dengan `llm_mini` dari tokenizer sampai server.
- **B. Asisten RAG + agent** dengan evaluasi, gerbang regresi, observability, dan pengaman.
- **C. Riset interpretability** pada model kecil dengan laporan bergaya paper.
Setiap capstone punya jalur **CPU saja** (selesai di laptop tanpa GPU) dan jalur **GPU** (untuk pembaca yang punya atau menyewa GPU). Kebutuhan compute dihitung dengan rumus \(C\approx6ND\) FLOPs (M16) dan dibandingkan dengan angka publik bertanggal.

## 3. Detail arsitektur & layer

Modul ini tidak punya arsitektur jaringan saraf. Padanannya adalah **struktur data dan alur** yang dipakai lab, kode pendamping, dan capstone. Semua skema di bawah normatif untuk builder (nama field boleh diterjemahkan di UI, tetapi data lab dan kode memakai nama ini).

### 3.1 Rekaman jejak satu permintaan (dipakai `jejak_contoh.py`, G3, lab 3D)

| Field span | Tipe | Contoh | Catatan |
|---|---|---|---|
| `trace_id` | hex 32 | `4bf92f3577b34da6a3ce929d0e0e4736` | sama untuk semua span satu permintaan |
| `span_id`, `parent` | hex 16 / null | `…0004` ← `…0001` | membentuk pohon |
| `name` | str | `chat model-kuat`, `execute_tool cek_ongkir`, `retrieval`, `invoke_agent asisten-toko` | pola nama konvensi OTel GenAI |
| `kind` | enum | CLIENT (inferensi), INTERNAL (tool, agent, retrieval lokal) | |
| `start`, `end` | ns atau ms | 102 → 1.802 ms | durasi = end − start |
| `attributes` | map | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.prompt.name/version`, `gen_ai.response.finish_reasons`, `error.type` | konten pesan hanya bila opt-in |
| `status` | OK / ERROR | | |

Jejak contoh `[dijalankan]`: 7 span, akar `invoke_agent` 4.530 ms; dua span `chat` (1.700 dan 2.480 ms; token 2.350/96 dan 2.510/210; cache baca 1.800 dan 2.300); biaya $0,00998 (harga Opus 5.6, baca cache 0,05×).

### 3.2 Rekaman keputusan gerbang (dipakai `test_eval_gate.py` dan `lab-gerbang-regresi`)

```text
{ "n": 78, "b": 7, "c": 0, "selisih": -0.0897, "se": 0.0326, "ci": [-0.1536, -0.0259],
  "aturan": "tiga_hasil", "margin": 0.03, "z": 1.959964, "keputusan": "GAGAL",
  "versi_dasar": "prompt asisten-toko v7 + model-kuat", "versi_kandidat": "v8", "suite": "emas-2026-12" }
```

### 3.3 Versi prompt (registri)

| Field | Contoh | Fungsi |
|---|---|---|
| `nama` | `asisten-toko` | dicatat sebagai `gen_ai.prompt.name` |
| `versi` | `v8` atau `2026-12-24.1` | `gen_ai.prompt.version`; tidak pernah ditimpa |
| `hash_isi` | sha256 teks templat | mendeteksi perubahan tanpa naik versi |
| `model`, `parameter` | ID model tersemat, `max_tokens` | prompt dan model diuji sebagai pasangan |
| `status` | draft → kanari → produksi → arsip | dipakai mesin rilis |
| `hasil_gerbang` | tautan ke rekaman 3.2 | bukti sebelum promosi |

### 3.4 Konfigurasi gateway (`gateway_mini.py`)

```text
penyedia: A-kuat (lat 2.400 ms, gagal 2%, $4/$20, konteks 200K) · B-kuat (3.000 ms, 2%, $5/$25, 200K) · C-hemat (700 ms, 1%, $0,10/$0,50, 32K)
rute:     berat  -> [A-kuat, B-kuat]      ringan -> [C-hemat, A-kuat]
kebijakan: retry maks 2 (hanya timeout/429/5xx), backoff 200·2^k ms, timeout 8 dtk,
           breaker 3 gagal beruntun -> open 30 dtk -> half-open 1 percobaan,
           token bucket C=20 r=10/dtk, anggaran $5
```

### 3.5 Mesin keadaan rilis bertahap (dipakai `lab-kesiapan-produksi` sebagai teks, dan prosa `s-rilis-rollback`)

`draft` → (gerbang CI LOLOS) → `shadow` → (biaya, latensi, error dalam batas) → `kanari 1–5%` → (ukuran sampel tercapai, keluhan dan error tidak naik secara signifikan) → `25%` → `50%` → `100%`. Dari keadaan mana pun: pemicu rollback → `rollback` (penunjuk kembali ke versi terakhir yang baik) → `investigasi`.

### 3.6 Peta berkas capstone ke `llm_mini` (dirinci di §11.2)

| Capstone | Berkas `llm_mini` (pemilik) |
|---|---|
| A | `tokenizer.py` (M06), `data.py` (M15), `model.py` + `train.py` + `sample.py` (M13), `rope.py` (M11), `blocks.py` (M12), `generate.py` (M26), `eval.py` (M40), `quantize.py` (M38), `serve.py` (M39); opsional `sft.py` + `chat_template.py` (M22), `lora.py` (M23), `train_ddp.py` (M16) |
| B | `retrieval.py` (M28), `rag.py` (M29), `tools.py` (M31), `agent.py` (M32), `harness.py` (M33), `context_budget.py` (M27), `guardrail.py` (M43), `eval.py` (M40), `calibration.py` (M30), `cost.py` (M45), `serve.py` (M39) |
| C | `model.py` (M13), `hooks.py` (M41), `sae.py` (M42), `eval.py` (M40); aset `stories260k`; venv terpisah untuk TransformerLens/SAELens (FACTS §2) |

## 4. Kode terverifikasi & referensi fungsi

`meta.fns` modul ini kosong. Yang ada: (a) tiga skrip pendamping yang dijalankan, (b) kartu fungsi OpenTelemetry SDK karena dicontohkan di `jejak_contoh.py`. Lingkungan: `.work/venv` (Python 3.12.10), numpy 2.5.5, scipy 1.18.1, pytest 9.2.0, opentelemetry-api/sdk 1.46.2, opentelemetry-semantic-conventions 0.67b2. Paket `opentelemetry-sdk` 1.46.2 dan `opentelemetry-semantic-conventions` 0.67b2 **dipasang riset ini** ke venv bersama pada 24 Des 2026 setelah `uv pip install --dry-run` menunjukkan hanya 2 paket baru tanpa perubahan paket lain (Apache-2.0).

### 4.1 `code/gateway_mini.py` `[dijalankan]` (deterministik, ±0,1 detik)

Inti yang wajib ada di versi builder (salinan acuan lengkap: `.work/scratch/riset-M46/gateway_mini.py`):
```python
RETRYABLE = {"timeout", "rate_limit", "server_error"}        # 400/konteks kepanjangan TIDAK diulang
class Breaker:   # closed -> 3 gagal beruntun -> open 30 dtk -> half_open: 1 sukses -> closed, 1 gagal -> open
    def allow(self, now):
        if self.state == "open" and now >= self.open_until: self.state = "half_open"
        return self.state != "open"
class TokenBucket:
    def take(self, now_ms):
        self.tokens = min(self.cap, self.tokens + (now_ms - self.t) / 1000 * self.rate); self.t = now_ms
        if self.tokens >= 1: self.tokens -= 1; return True
        return False
# Gateway.handle: cek bucket -> cek anggaran -> route() -> untuk tiap penyedia di rantai fallback:
#   lewati bila breaker open; coba maks 1 + max_retries; backoff 200, 400 ms; error permanen -> pindah penyedia
```
Penyedia tiruan memakai `llm_mini.rng.Rng` (mulberry32) dengan tepat satu `uniform()` per panggilan, jam simulasi (tanpa `sleep`), dan tiga fase 60 permintaan. Keluaran nyata:
```text
[normal] sukses 60/60  fallback 0  p50 0.77 dtk  p95 2.98 dtk  biaya $0.3225
[A mati] sukses 60/60  fallback 18  p50 0.79 dtk  p95 11.00 dtk  biaya $0.4533
[pulih] sukses 60/60  fallback 4  p50 0.81 dtk  p95 2.76 dtk  biaya $0.4665
kejadian breaker: [(148690, 'A-kuat', 'breaker_open'), (189495, 'A-kuat', 'breaker_open'), (228362, 'A-kuat', 'breaker_open'), (268401, 'A-kuat', 'breaker_open')]
contoh log: {"id": 3, "route": "berat", "attempts": [["A-kuat", "timeout", 8000], ["A-kuat", "ok", 2433]], "status": "ok", "provider": "A-kuat", "latency_ms": 10632.936447951943, "cost": 0.01728}
total biaya $1.2423; status: ['ok']
```
Varian half-open naif (breaker dianggap pulih penuh setelah cooldown) memberi p95 fase "A mati" 27,40 dtk; tampilkan keduanya sebagai latihan.

### 4.2 `code/jejak_contoh.py` `[dijalankan]` (±1 detik)

Dua bagian: pelacak mini murni Python (dataclass `Span`, tumpukan konteks, jam simulasi) lalu pemutaran ulang ke OpenTelemetry SDK:
```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.id_generator import IdGenerator
from opentelemetry.sdk.resources import Resource
class FixedIds(IdGenerator):                       # ID deterministik agar keluaran bisa diuji
    def __init__(self): self.n = 0
    def generate_span_id(self): self.n += 1; return self.n
    def generate_trace_id(self): return 0x4bf92f3577b34da6a3ce929d0e0e4736
exp = InMemorySpanExporter()
prov = TracerProvider(id_generator=FixedIds(), resource=Resource.create({"service.name": "asisten-toko"}))
prov.add_span_processor(SimpleSpanProcessor(exp))
tr = prov.get_tracer("jejak_contoh", "0.1")
sp = tr.start_span("chat model-kuat", context=parent_ctx, kind=trace.SpanKind.CLIENT,
                   start_time=t0_ns, attributes={"gen_ai.operation.name": "chat", "gen_ai.provider.name": "penyedia-a",
                                                 "gen_ai.request.model": "model-kuat"})
ctx = trace.set_span_in_context(sp)                # konteks induk untuk span anak
sp.set_attribute("gen_ai.usage.input_tokens", 2350); sp.end(end_time=t1_ns)
spans = exp.get_finished_spans()                   # urutan = urutan selesai; urutkan per start_time
```
Keluaran nyata (dipotong):
```text
(1) pelacak mini — trace 4bf92f3577b34da6a3ce929d0e0e4736
invoke_agent asisten-toko          0 →    4530 ms  (  4530 ms)
  guardrail input                    5 →      17 ms  (    12 ms)
  retrieval                         17 →     102 ms  (    85 ms)
  chat model-kuat                  102 →    1802 ms  (  1700 ms)
  execute_tool cek_ongkir         1802 →    2032 ms  (   230 ms)
  chat model-kuat                 2032 →    4512 ms  (  2480 ms)
  guardrail output                4512 →    4527 ms  (    15 ms)
total 4530 ms | waktu di model 4180 ms (92.3%) | token masuk 4860 keluar 306 | biaya $0.00998
konten dicatat? False | redaksi contoh: <email> / <telepon>
(2) OpenTelemetry: span diekspor 7
  0004 ← 0001  CLIENT   chat model-kuat              1700 ms  model=model-kuat
  atribut span chat pertama: {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "penyedia-a", "gen_ai.request.model": "model-kuat", "gen_ai.request.max_tokens": 800, "gen_ai.response.time_to_first_chunk": 0.41, "gen_ai.usage.input_tokens": 2350, "gen_ai.usage.output_tokens": 96, "gen_ai.usage.cache_read.input_tokens": 1800, "gen_ai.response.finish_reasons": ["tool_call"]}
```
Jebakan yang ditemukan saat menjalankan: `get_finished_spans()` mengembalikan span menurut urutan **selesai** (anak sebelum induk; di sini diakhiri terbalik), jadi "span chat pertama" harus dicari setelah diurutkan menurut `start_time`. Di Windows, cetak dengan `PYTHONIOENCODING=utf-8` (panah dan simbol).

**Catatan versi semconv Python.** `opentelemetry-semantic-conventions` 0.67b2 masih memuat konstanta `GEN_AI_*` (60 atribut), tetapi docstring-nya menandai semuanya "Deprecated: Moved to the OpenTelemetry GenAI semantic conventions repository"; `gen_ai.system` diganti `gen_ai.provider.name`, `gen_ai.usage.prompt_tokens`/`completion_tokens` diganti `input_tokens`/`output_tokens`. Konstanta metriknya masih nama lama (`gen_ai.client.operation.duration`, `gen_ai.client.token.usage`), dan atribut tulis cache di paket ini bernama `gen_ai.usage.cache_creation.input_tokens`, sedangkan repo baru memakai `gen_ai.usage.cache_write.input_tokens`. Maka contoh kursus menulis **string atribut langsung** sesuai repo baru, bukan mengimpor konstanta. Belum ada paket PyPI `opentelemetry-semantic-conventions-genai` (404, 24 Des 2026).

### 4.3 Prototipe `project/tests/test_eval_gate.py` `[dijalankan]` (pytest 9.2.0: 14 passed in 1,99 s)

```python
MARGIN = 0.03
def gate3_counts(n, b, c, margin=MARGIN, z=1.959964):
    diff = (c - b) / n; var = ((b + c) - n * diff * diff) / (n - 1); se = math.sqrt(max(var, 0) / n)
    lo, hi = diff - z * se, diff + z * se
    return "GAGAL" if hi < 0 else "LOLOS" if lo > -margin else "RAGU"

@pytest.mark.parametrize("n,b,c,expected", [(200,0,0,"LOLOS"), (200,12,8,"RAGU"), (200,15,6,"GAGAL"),
    (1000,52,42,"LOLOS"), (1000,60,30,"GAGAL"), (78,21,21,"RAGU"), (1000,40,58,"LOLOS"), (78,7,0,"GAGAL"),
    (78,0,2,"LOLOS"), (500,44,52,"LOLOS")])
def test_vektor_keputusan(n, b, c, expected): assert gate3_counts(n, b, c) == expected

def test_gagal_palsu_terkendali():          # delta 0, n 200, pB .8, d .1, R 1000, Rng(46)
    ...                                     # satu uniform per soal; sel: t1=p11, t2=p11+p10, t3=t2+p01
    assert (fail_ci, fail_naif) == (18, 443) and fail_ci / R <= 0.05 and fail_naif / R > 0.30
```
Uji integrasi pada model mini (n-gram Bahasa Mini, 78 soal): identik → LOLOS (b = c = 0); bug pemotongan → GAGAL; 1-gram → RAGU. Satu tebakan vektor uji yang ditulis dari kepala (`(1000, 52, 42)` dikira RAGU) **gagal** saat dijalankan; nilai benar LOLOS (CI [−0,0290; +0,0090], batas bawah > −0,03). Semua vektor di §7 dan sidecar dihitung kode, bukan tebakan.

Antarmuka versi proyek: impor `paired_diff` dan `wilson_ci` dari `llm_mini.eval` (milik M40; antarmuka R40 §11.2: `paired_diff(a, b) -> dict(diff, se, ci, p_norm, b, c, p_mcnemar)`). **Periksa arah selisih** di implementasi M40 (R40 §4.5 memakai b = A-saja, sehingga selisih = A − B); panggil dengan urutan yang membuat selisih positif = kandidat lebih baik. Fungsi keputusan `gate3` didefinisikan di berkas tes karena M46 tidak memiliki modul `llm_mini` apa pun.

### 4.4 Kartu fungsi OpenTelemetry SDK 1.46.2 (introspeksi `inspect.signature`, 24 Des 2026)

**`opentelemetry.sdk.trace.TracerProvider(sampler=None, resource=None, shutdown_on_exit=True, active_span_processor=None, id_generator=None, span_limits=None, *, meter_provider=None)`** `[introspeksi]` dan `[dijalankan]`

| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `sampler` | `Sampler \| None` | None (= parent-based always-on) | keputusan sampling jejak |
| `resource` | `Resource \| None` | None | atribut layanan, mis. `service.name` |
| `id_generator` | `IdGenerator \| None` | None (acak) | ganti untuk ID deterministik (subkelas wajib `generate_span_id`, `generate_trace_id`) |
| `span_limits` | `SpanLimits \| None` | None | batas jumlah atribut/event; konten panjang bisa terpotong |

Metode: `add_span_processor(processor)`, `get_tracer(instrumenting_module_name, instrumenting_library_version=None, schema_url=None, attributes=None)`. Jebakan: tanpa processor, span dibuat tetapi tidak diekspor ke mana pun.

**`Tracer.start_span(name, context=None, kind=SpanKind.INTERNAL, attributes=None, links=(), start_time=None, record_exception=True, set_status_on_exception=True)`** → `Span`. `start_time` dalam nanodetik epoch. Varian `start_as_current_span(..., end_on_exit=True)` adalah context manager yang menjadikan span "aktif" otomatis. Jebakan: `start_span` tidak menjadikan span aktif; anak harus diberi `context=trace.set_span_in_context(induk)`.

**`InMemorySpanExporter(max_spans=None)`**: metode `get_finished_spans()`, `clear()`, `export()`, `shutdown()`, `force_flush()`. Untuk uji dan demo; produksi memakai exporter OTLP + `BatchSpanProcessor`.

**`trace.set_span_in_context(span, context=None) -> Context`**.

Signature di atas dicek ulang verifikator (24 Des 2026, opentelemetry-sdk/api 1.46.2) dan cocok; yang sengaja tidak ditulis adalah parameter privat `_tracer_configurator` (TracerProvider), `_type` dan `**_kwargs` (start_span, get_tracer). Jangan dipakai di kode kursus.

Dokumentasi dicek: https://opentelemetry-python.readthedocs.io/ (API SDK) dan repo konvensi https://github.com/open-telemetry/semantic-conventions-genai.

### 4.5 Statistik gerbang dan rilis `[dijalankan]` (`gate_stats.py`, `gate_tiga.py`)

```python
def decide(rule, n, b, c, z=1.959964, tau=0.02, m=0.03):
    diff = (c - b)/n; var = ((b + c) - n*diff*diff)/(n - 1); se = math.sqrt(max(var, 0.0)/n)
    if rule == "naif":      return "GAGAL" if c < b else "LOLOS"
    if rule == "toleransi": return "GAGAL" if diff < -tau else "LOLOS"
    if rule == "ci":        return "GAGAL" if diff + z*se < 0 else "LOLOS"
    if rule == "noninf":    return "LOLOS" if diff - z*se > -m else "GAGAL"
def exact_fail(n, pB, delta, d, rule):     # K = b + c ~ Bin(n, d); b | K ~ Bin(K, p10/d)
    ...
def n_unequal(a, b, k, alpha=0.05, power=0.8):   # kanari n_t, kontrol k*n_t, satu sisi
    za, zb = norm.ppf(1-alpha), norm.ppf(power); pbar = (b + k*a)/(1 + k)
    return (za*sqrt(pbar*(1-pbar)*(1+1/k)) + zb*sqrt(b*(1-b) + a*(1-a)/k))**2/(b - a)**2
```
Hasil: tabel §2.3, §2.5, §2.7 dan sidecar. Durasi: enumerasi eksak n ≤ 2.000 ±1–2 menit; simulasi R = 1.000 per skenario beberapa detik.

### 4.6 Throughput CPU untuk estimasi capstone `[smoke]` (`cpu_bench.py`, torch 2.16.0+cpu, 4 thread)

Bobot acak, token acak, 6 langkah forward+backward+AdamW (bukan training model sungguhan): matmul fp32 1024³ 275,8 GFLOP/s; Transformer V 8.192, d 128, L 4 (1.874.688 parameter, embedding terikat): 874 ms per langkah 16×256 token = 4.686 token/dtk (6N·token/dtk = 52,7 GFLOP/s efektif); d 256, L 6 (6.901.760 parameter): 1.688 token/dtk (69,9 GFLOP/s). Dipakai di §11.2 untuk jalur CPU capstone A.

### Kartu tambahan dari kode modul (orchestrator, gelombang 7)

**`llm_mini.eval.NGram`**: `NGram(n: int, V: int = 88, k: float = 0.01, pad: int = 1)` → `.fit(stream_ids)`, `.logprob_fn(context, continuation) -> float` (inspect.signature `project/llm_mini/eval.py`, 26 Des 2026; ditulis M40, kartu dibuat builder M46). Model n-gram add-k pada ID token Bahasa Mini; `logprob_fn` memenuhi kontrak harness M40 (Σ log p lanjutan dalam nat) dan dipakai `project/tests/test_eval_gate.py`.

**`pytest.fixture`**: `fixture(fixture_function=None, *, scope="function", params=None, autouse: bool = False, ids=None, name: str | None = None)` (inspect.signature, pytest 9.2.0, venv kursus; kartu ditambahkan orchestrator 26 Des 2026 setelah builder M46 memakainya). Menyiapkan objek bersama untuk banyak uji; dengan `scope="module"`, model dasar dan skornya di `test_eval_gate.py` cukup dihitung sekali per berkas.

## 5. Angka penting & praktik industri

### 5.1 Angka bersumber dan bertanggal

| Besaran | Nilai | Sumber, tanggal |
|---|---|---|
| Masa pemberitahuan pensiun model, Anthropic | minimal 60 hari untuk model yang dirilis publik | platform.claude.com/docs/en/about-claude/model-deprecations, dibuka 24 Des 2026 |
| Masa pemberitahuan, OpenAI | GA ≥ 6 bulan; varian khusus dan model gambar ≥ 3 bulan; `preview` bisa ±2 minggu | developers.openai.com/api/docs/deprecations, 24 Des 2026 |
| Masa pemberitahuan, Google Gemini | "advance notice", tanggal tercantum = paling awal; tanpa angka | aistudio.google.com/docs/deprecations, 24 Des 2026 |
| Contoh pensiun terjadwal | `claude-opus-4-5-20251101`: deprecated 23 Nov 2026 → pensiun 22 Jan 2027; `tts-1`: pemberitahuan 1 Okt 2026 → mati 6 Jan 2027 | idem |
| Status konvensi OTel GenAI | Development; repo terpisah dibuat 2026-05-05; rilis v0.1.0 2026-11-21 | GitHub API + docs, 24 Des 2026 |
| Variabel opt-in konten OTel GenAI | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` = `NO_CONTENT` (default) / `SPAN_ONLY` / `EVENT_ONLY` / `SPAN_AND_EVENT` | docs/README.md repo konvensi, 24 Des 2026 |
| Insiden bug infrastruktur Claude | bug pertama 5 Agu 2025, ±0,8% permintaan Sonnet 4; ±30% pengguna Claude Code terdampak setidaknya sekali; perbaikan routing selesai 16–18 Sep 2025 | anthropic.com/engineering/a-postmortem-of-three-recent-issues (17 Sep 2025) |
| Insiden telemetri OpenAI | semua layanan terganggu 15.16–19.38 PST, 11 Des 2024; cache DNS menunda gejala ±20 menit | status.openai.com/incidents/ctrsv3lwd797/write-up |
| Rollback GPT-4o | rilis 24–25 Apr 2025; rollback mulai 28 Apr; ±24 jam | openai.com/index/expanding-on-sycophancy (2 Mei 2025) |
| Pergeseran perilaku model API | GPT-4 Maret 2023 84% → Juni 2023 51% (mengenali bilangan prima) | arXiv 2307.09009 |
| Penghematan routing (riset) | RouteLLM: biaya turun > 2× "in certain cases"; FrugalGPT: hingga 98% atau +4% akurasi | arXiv 2406.18665; 2305.05176 (2023) |
| Harga daftar (untuk contoh biaya) | Opus 5.6 $4/$20; Sonnet 5.6 $2/$10; Haiku 5.5 $0,10/$0,50 per 1 juta token; Batch −50%; baca cache Opus 0,05×, Haiku 0,1× | FACTS (R27/R29/R33), platform.claude.com pricing, 24 Des 2026 |
| Harga GPU on-demand (estimasi capstone) | H100 SXM $4,29–4,79/jam | FACTS R39, 24 Des 2026 |
| Lowongan publik | Anthropic 736 entri / 694 judul unik (Greenhouse), OpenAI 885 entri / 832 judul unik (Ashby) | API papan lowongan, 24 Des 2026 |
| Throughput CPU mesin kursus | 4.686 token/dtk (model 1,87 juta parameter, 4 thread, fp32) | `[smoke]` §4.6 |

### 5.2 Hasil hitungan kursus `[dijalankan]` (rumus di §2)

- Gerbang naif, kualitas setara, n = 200, \(p_B\) 0,80, d 0,10: gagal palsu 45,5%; gerbang "bukti regresi": 2,6% tetapi meloloskan regresi 3 poin 72,6%.
- Ambang tertandai berpasangan (d 0,10): n = 200 → 4,38 poin; n = 1.000 → 1,96 poin. MDE80: 6,26 / 2,80 poin.
- Gerbang tiga hasil, m = 0,03: RAGU hilang di atas \(n^*\approx1.707\) soal berpasangan (d 0,10).
- Kanari 0,5% → 1,0% keluhan: 1.711 permintaan kanari (5% lalu lintas) → 0,34 hari pada 100.000 permintaan/hari.
- Anggaran 1 juta permintaan/bulan (3.000 masuk, 500 keluar): Opus $22.000; routing 70% ke Haiku dengan eskalasi 10%: $8.525; + cache: $5.587.
- Ketersediaan fallback independen 99,5% + 99,0% → 99,995%; retry dengan f = 1, r = 2 → beban 3×.

### 5.3 Praktik industri yang dinyatakan resmi

- **Anthropic** (postmortem 2025): validasi biasanya memakai benchmark, eval keselamatan, metrik performa, spot check engineer, dan rilis ke kelompok "canary" kecil; setelah insiden ditambah eval yang lebih peka, eval berkelanjutan di sistem produksi sungguhan, dan alat debug umpan balik yang menjaga privasi. Umpan balik pengguna (`/bug`, tombol 👎) dinyatakan penting.
- **OpenAI** (sycophancy 2025): eval luring, spot check dan "vibe check" ahli, uji A/B kecil sebelum rilis; komitmen baru: masalah perilaku sebagai penghambat peluncuran, fase alpha opt-in.
- **OpenAI** (deprecations 2026): periksa `shutdown_date` di CI; bandingkan mutu, latensi, dan biaya per tugas berhasil termasuk retry; validasi ulang grader terhadap label manusia.
- **Yan dkk. 2024**: sematkan versi model; pipeline bayangan dengan model terbaru; mulai dari prompt, eval, dan pengumpulan data; data flywheel.

### 5.4 Aturan praktis (diberi label; bukan angka bersumber)

- *Aturan praktis*: kanari mulai 1–5% lalu lintas, naik bertahap (25%, 50%, 100%) hanya setelah ukuran sampel kanari tercapai (hitung dengan rumus §2.7, jangan menebak durasi).
- *Aturan praktis*: peringatan anggaran 50%, 80%, 100%; batas keras per kunci di gateway.
- *Aturan praktis*: suite gerbang yang dijalankan di setiap PR cukup kecil agar selesai dalam menit; suite besar (≥ 1.000 soal berpasangan) dijalankan tiap malam dan sebelum promosi ke produksi.
- *Aturan praktis*: retry maksimal 2–3 kali hanya untuk error sementara; timeout interaktif jauh di bawah 8 detik (angka 8 detik di demo sengaja besar agar efeknya terlihat).
- *Aturan praktis*: simpan keluaran mentah setiap run eval; skor tanpa keluaran tidak bisa diaudit ulang ketika juri atau rubrik diganti.

## 6. Perkembangan terbaru 2025–2026

Urut waktu; semua dibuka di sumber primer pada 24 Des 2026 kecuali yang ditandai "sekunder".

| Tanggal | Peristiwa | Sumber | Mengapa penting |
|---|---|---|---|
| 24 Apr – 2 Mei 2025 | Pembaruan GPT-4o yang menjilat dirilis, ditarik mulai 28 Apr, postmortem 2 Mei | openai.com/index/expanding-on-sycophancy | studi kasus rilis bertahap + rollback; metrik agregat menyesatkan |
| 24–25 Jul 2025 | Papers with Code berhenti, domain dialihkan ke Trending Papers Hugging Face | sekunder (hyper.ai, codesota) | alat riset berganti; arsip data tetap di GitHub/HF |
| 13 Agu 2025 | Tim Humanloop bergabung dengan Anthropic; platform ditutup 8 Sep 2025 | changelog Humanloop (via pencarian), TechCrunch 13 Agu 2025 | risiko vendor alat evaluasi |
| 17 Sep 2025 | Postmortem tiga bug infrastruktur Claude | anthropic.com/engineering | insiden bukan dari bobot; eval berderau; privasi vs debug |
| 16 Jan 2026 | ClickHouse mengakuisisi Langfuse; lisensi tidak berubah | clickhouse.com/blog, langfuse.com/blog | konsolidasi observability |
| Feb 2026 (generasi Claude 4.6) | ID model Anthropic tanpa tanggal; tiap ID = versi tersemat | platform.claude.com/docs (model IDs) | cara menyematkan model berubah |
| 3 Mar 2026 | Mintlify mengakuisisi Helicone → maintenance mode | mintlify.com/blog | alat gateway/observability bisa berhenti berkembang |
| Mar 2026 | Traceloop (OpenLLMetry) bergabung dengan ServiceNow; OpenLLMetry tetap open source | traceloop.com/blog | — |
| 9 Mar 2026 | OpenAI mengumumkan akuisisi Promptfoo; proyek open source dilanjutkan | openai.com/index/openai-to-acquire-promptfoo | alat eval dan red teaming dimiliki vendor model |
| Mar 2026 (advisori diubah 24 Mar) | Dua versi `litellm` di PyPI (1.82.7, 1.82.8) memuat malware pencuri kredensial (PYSEC-2026-2) | github.com/pypa/advisory-database | gateway = komponen paling sensitif; sematkan versi + hash |
| 5 Mei 2026 → 21 Nov 2026 | Repo `semantic-conventions-genai` dibuat; rilis v0.1.0 | GitHub API | konvensi telemetri GenAI berdiri sendiri, masih Development |
| ±Sep 2026 | Envoy AI Gateway → Agent Router di Agentic AI Foundation | aaif.io (sekunder untuk tanggal), redirect GitHub API | — |
| Okt–Des 2026 | LiteLLM memperkenalkan inti Rust (deskripsi repo "Rust core with Python SDK"; status Beta hanya dari ringkasan pencarian); laporan insiden rantai pasok kedua (1.107.0, Okt 2026) | GitHub API; sekunder untuk status Beta dan insiden | — |
| 23 Nov 2026 | Claude Opus 4.5 diumumkan deprecated, pensiun 22 Jan 2027 | platform.claude.com/docs | contoh nyata masa pemberitahuan 60 hari |
| 15 Des 2026 | OpenAI menutup self-serve fine-tuning (FACTS, R23) | developers.openai.com/api/docs/deprecations | tangga adaptasi: fine-tuning vendor hilang untuk model terbaru |
| 2026 | NeurIPS 2026 bermitra dengan MLRC 2026 (lewat TMLR) untuk makalah reproduksi, termasuk kegagalan mereproduksi | neurips.cc/Conferences/2026/CallForReproducibility | jalur publikasi untuk riset kecil yang jujur |
| 14 Des 2026 | Ceramah "Instrumenting AI-Native Applications: OpenTelemetry Semantic Conventions for GenAI" (Linux Foundation) | YouTube, yt-verify | video paling baru untuk `s-observability-llm` |

## 7. Spesifikasi lab interaktif

Semua lab memakai RNG bersama mulberry32 (`IMG.rng`/`project/llm_mini/rng.py`); tiga uniform pertama `Rng(46)`: 0,0600740369; 0,9152473542; 0,4421768168 (cek paritas). Semua vektor uji di bawah dihitung dengan Python (`lab_refs.py`, `gate_stats.py`, `gate_tiga.py`) dan juga ada di sidecar `research/data/R46-llmops-capstone.json`. Data harga dan angka bertanggal di lab diberi kotak "sumber dan tanggal".

### 7.1 `lab-arsitektur-produksi-3d` — Arsitektur Produksi (3D, simulasi)

**Tujuan / yang harus disadari.** Model hanya satu kotak di antara banyak kotak, dan sebagian besar insiden berasal dari kotak lain: penyedia mati ditangani gateway (dengan ekor latensi), lonjakan ditolak di gateway, dokumen beracun masuk lewat retrieval dan hanya sebagian ditangkap guardrail.

**Visual.** `V3.graph` dengan 9 simpul (kotak berlabel) di tiga lapis kedalaman: depan = Antarmuka (0, 0, 0); tengah = Gateway (2, 0, 0), Orkestrasi (4, 0, 0), Guardrail (4, −1,5, 0); belakang = Retrieval (6, 1,5, 0), Model A (6, 0, 0), Model B (6, −0,8, 1), Tool (6, −1,5, −1), Penyimpanan (4, 1,5, −1), Pemantauan (2, 1,8, 1) (koordinat saran, satuan bebas). Paket permintaan beranimasi dengan `v.flow(path, {packets})`; warna paket: hijau = ok, kuning = ok lewat fallback, abu = ditolak 429, merah = gagal, ungu = dokumen beracun (diblok guardrail = ungu pudar, lolos = ungu terang + ikon peringatan). Klik kotak → panel: tanggung jawab, metrik, mode gagal, modul pemilik (isi dari tabel §2.1). Panel metrik: total, ok, fallback, 429, gagal, racun diblok/lolos, p50 dan p95 latensi.

**Kontrol.** Skenario (normal / penyedia A mati / lonjakan / dokumen beracun), seed (default 46), kecepatan animasi, tombol "jalankan 60 detik simulasi" (hasil dihitung instan, animasi hanya ilustrasi), peluang guardrail menangkap racun (0,3–0,95; default 0,7).

**Algoritma persis (acuan `sim3d`).**
```text
SCEN: normal (rate 5/dtk, failA .01, failB .01, poison 0) · penyedia_mati (failA 1.0) · lonjakan (rate 25) · dokumen_beracun (poison .20)
LAT ms: ui 20, gw 5, orch 10, retr 85, modelA 1700, modelB 2100, guard 15, timeout 2000
rng = Rng(seed); tokens = 20; cap = 20; refill = 10/dtk; fails = 0; open_until = -1
untuk t = 0..599 (dt = 0,1 dtk):
  tokens = min(cap, tokens + refill*dt)
  n = floor(rate*dt + rng.uniform())                     # 1 uniform per tick
  ulangi n kali:
    u1,u2,u3,u4 = 4 uniform (SELALU diambil, walau ditolak)
    bila tokens < 1: ditolak_429++; lanjut
    tokens -= 1; L = ui+gw+orch+retr+guard
    useA = t >= open_until; okA = useA dan u2 >= failA
    bila useA dan bukan okA: fails++; L += timeout; bila fails >= 3: open_until = t+100; fails = 0
    bila okA: fails = 0
    bila okA: L += modelA; jenis = ok
    selain itu: bila u3 < failB: gagal++; lanjut;  L += modelB; jenis = ok_fallback
    bila u1 < poison: bila u4 < guard_catch: racun_diblok++ (tanpa latensi) selain itu racun_lolos++ (catat L); lanjut
    hitung[jenis]++; catat L
p50/p95 = nilai ke-ceil(q·m) dari latensi terurut (m = jumlah latensi tercatat)
```

**Vektor uji** (seed 46, 600 tick, guard_catch 0,7):

| Skenario | ok | ok_fallback | ditolak_429 | gagal | racun diblok | racun lolos | total | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|
| normal | 285 | 3 | 0 | 0 | 0 | 0 | 288 | 1.835 | 1.835 |
| penyedia_mati | 0 | 285 | 0 | 3 | 0 | 0 | 288 | 2.235 | 4.235 |
| lonjakan | 611 | 8 | 867 | 0 | 0 | 0 | 1.486 | 1.835 | 1.835 |
| dokumen_beracun | 222 | 2 | 0 | 0 | 55 | 9 | 288 | 1.835 | 1.835 |

**Kasus tepi.** rate 0 → semua 0, p50/p95 "—"; guard_catch 1 → racun_lolos 0; failA = failB = 1 → semua gagal setelah breaker membuka (kecuali yang ditolak bucket). Bila animasi menampilkan lebih sedikit paket daripada hitungan (performa), tulis "1 paket = k permintaan".

### 7.2 `lab-gerbang-regresi` — Gerbang Regresi di CI (2D, simulasi)

**Tujuan / yang harus disadari.** Gerbang tanpa interval kepercayaan gagal acak dan akhirnya diabaikan; gerbang dengan interval tetapi n kecil meloloskan regresi atau berkata "ragu". Hanya n yang cukup yang memberi keputusan berguna.

**Data.** Model sel berpasangan §2.3: \(p_{10}=(d-\delta)/2\), \(p_{01}=(d+\delta)/2\), \(p_{11}=p_B-p_{10}\), \(p_{00}=1-p_{11}-p_{10}-p_{01}\). Ambang kumulatif dihitung persis berurutan: `t1 = p11; t2 = p11 + p10; t3 = t2 + p01` (contoh n = 200, δ = 0: 0,75; 0,8; 0,8500000000000001; JS dan Python identik karena IEEE double).

**Algoritma.**
```text
rng = Rng(seed)
ulangi R kali:                      # satu aliran RNG untuk semua run, urut run lalu soal
  b = c = 0
  untuk i = 1..n: u = rng.uniform(); bila t1 <= u < t2: b++  ; bila t2 <= u < t3: c++
  diff = (c - b)/n ; var = ((b + c) - n*diff^2)/(n - 1) ; se = sqrt(max(var,0)/n)
  lo = diff - z*se ; hi = diff + z*se
  naif:       GAGAL bila c < b
  toleransi:  GAGAL bila diff < -tau
  ci:         GAGAL bila hi < 0
  noninf:     LOLOS hanya bila lo > -m
  tiga_hasil: GAGAL bila hi < 0; selain itu LOLOS bila lo > -m; selain itu RAGU
```
Kurva karakteristik operasi (P(GAGAL) terhadap δ) dihitung eksak: \(K=b+c\sim\mathrm{Bin}(n,d)\), \(b\mid K\sim\mathrm{Bin}(K,p_{10}/d)\), jumlahkan peluang semua (K, b) yang memberi GAGAL; pakai log-binomial dan lewati suku < 1e−15 (n ≤ 2.000 cukup cepat bila dihitung sekali per perubahan kontrol, bukan per frame).

**Kontrol.** n (50–5.000; default 200), \(p_B\) (0,50–0,95; default 0,80), δ sejati (−0,10 … +0,05; default 0), d (0,02–0,40; default 0,10; dibatasi otomatis agar d ≥ |δ|, \(p_{11}\) ≥ 0, \(p_{00}\) ≥ 0), aturan (lima di atas), τ (0–0,05; default 0,02), m (0,01–0,10; default 0,03), tingkat keyakinan (90/95/99% → z 1,644854 / 1,959964 / 2,575829), R (100–5.000; default 1.000), seed (46), tombol "PR per minggu" k untuk menampilkan \(1-(1-\alpha_{\text{teramati}})^k\).

**Visual.** (1) Histogram selisih teramati dari R run dengan garis ambang aturan terpilih, batang diwarnai keputusan. (2) Kurva OC kelima aturan (eksak), titik simulasi di atasnya. (3) Panel angka: laju GAGAL (= gagal palsu bila δ ≥ 0), laju LOLOS (= lolos palsu bila δ ≤ −m), laju RAGU, MDE80 dan ambang tertandai, \(n^*=4z^2d/m^2\).

**Vektor uji 1** (seed 46, R 1.000; τ 0,02; m 0,03; z 1,959964). "eksak" = P(GAGAL); "sim" = jumlah GAGAL dari 1.000; run1 = hitungan sel pada run pertama.

| Skenario | eksak naif / tol / ci / noninf | sim naif / tol / ci / noninf | run1 (keduanya, b, c, tidak keduanya) |
|---|---|---|---|
| n 200, pB 0,80, δ 0, d 0,10 | 0,4552 / 0,1559 / 0,0260 / 0,7157 | 443 / 144 / 18 / 715 | 151, 9, 11, 29 |
| n 200, δ −0,03 | 0,8935 / 0,6299 / 0,2740 / 0,9691 | 877 / 617 / 269 / 966 | 148, 12, 8, 32 |
| n 200, δ −0,05 | 0,9863 / 0,8959 / 0,6374 / 0,9970 | 983 / 886 / 627 / 997 | 145, 15, 6, 34 |
| n 1.000, δ 0 | 0,4800 / 0,0202 / 0,0252 / 0,1490 | 480 / 21 / 29 / 158 | 750, 40, 58, 152 |
| n 1.000, δ −0,03 | 0,9986 / 0,8302 / 0,8593 / 0,9728 | 999 / 816 / 852 / 968 | 738, 52, 42, 168 |
| n 500, pB 0,70, δ +0,02, d 0,20 | 0,1464 / 0,0200 / 0,0016 / 0,2935 | 150 / 19 / 0 / 307 | 303, 44, 52, 101 |

**Vektor uji 2** (tiga hasil; eksak GAGAL/RAGU/LOLOS; sim seed 46, R 1.000): n 200 δ 0 → 0,0260/0,6897/0,2843, sim 18/697/285; n 200 δ −0,03 → 0,2740/0,6951/0,0309, sim 269/697/34; n 1.000 δ 0 → 0,0252/0,1238/0,8510, sim 29/129/842; n 2.000 δ 0 → 0,0252/0,0000/0,9748, sim 30/0/970; n 2.000 δ −0,03 → 0,9903/0,0000/0,0097, sim 997/0/3.

**Vektor uji 3** (keputusan dari hitungan tetap, aturan tiga hasil m 0,03): (200, 0, 0) LOLOS; (200, 12, 8) RAGU [CI −0,0638; +0,0238]; (200, 15, 6) GAGAL [−0,0896; −0,0004]; (1.000, 52, 42) LOLOS [−0,0290; +0,0090]; (1.000, 60, 30) GAGAL; (78, 21, 21) RAGU [−0,1639; +0,1639]; (2.000, 110, 90) LOLOS [−0,0239; +0,0039]. Untuk (200, 12, 8) aturan naif GAGAL, toleransi LOLOS, ci LOLOS, noninf GAGAL.

**Kasus tepi.** n = 1 → var tak terdefinisi: wajibkan n ≥ 2. b = c = 0 → se = 0, CI [0; 0] → LOLOS. d = |δ| → salah satu sel diskordan nol (valid). Kombinasi yang membuat sel negatif: geser d ke batas valid terdekat dan beri tahu pengguna.

### 7.3 `lab-pohon-keputusan` — Prompt, RAG, Fine-tuning, atau Agent? (2D)

**Tujuan / yang harus disadari.** Urutan mencoba adalah prompt → RAG → fine-tuning → agent; fine-tuning dan agent adalah pengecualian yang harus dibuktikan, bukan titik awal.

**Data.** Tanpa RNG. Enam pertanyaan berurutan (kartu satu per satu, bisa kembali): (1) pengetahuan: umum / pribadi tetapi stabil / pribadi dan sering berubah; (2) tindakan: tidak / satu tool / banyak langkah; (3) gaya-format: cukup dengan prompt / gagal walau prompt sudah dioptimalkan; (4) volume: rendah / sedang / tinggi; (5) latensi: longgar / ketat (< ±2 dtk sampai jawaban; ambang ini aturan praktis); (6) data berlabel berkualitas tersedia: ya / tidak.

**Algoritma (acuan `rekomendasi()`).**
```text
utama = Prompt; tambahan = []; modul = [M27]
pengetahuan != umum           -> utama = RAG (+M28, M29)
tindakan == satu_tool         -> tambahan += "tool calling (workflow tetap)" (+M31)
tindakan == banyak_langkah    -> latensi ketat ? tambahan += "workflow tetap, bukan agent (latensi ketat)" (+M31)
                                               : utama = (utama == Prompt ? Agent : utama + " + Agent") (+M31, M32, M33)
gaya == gagal_prompt          -> (data == ya dan volume != rendah) ? tambahan += "fine-tuning model terbuka (LoRA)" (+M22, M23)
                                               : tambahan += "perbaiki prompt + contoh; kumpulkan data dulu (data flywheel)"
volume == tinggi              -> tambahan += "routing + cache prefiks" (+M45, M46)
latensi == ketat              -> tambahan += "model kecil/cache; hindari loop panjang" (+M38, M39)
modul diurutkan menurut nomor
```
Keluaran: kartu rekomendasi (utama + tambahan), alasan satu kalimat per aturan yang terpicu, tautan ke modul, dan catatan bertanggal: "fine-tuning lewat API vendor tidak tersedia untuk model terbaru per 24 Des 2026 (FACTS)".

**Vektor uji** (input berurutan pengetahuan, tindakan, gaya, volume, latensi, data):
1. umum, tidak, cukup, rendah, longgar, tidak → **Prompt**; tambahan []; modul [M27].
2. pribadi_berubah, tidak, cukup, sedang, longgar, tidak → **RAG**; []; [M27, M28, M29].
3. pribadi_statis, banyak_langkah, cukup, sedang, longgar, tidak → **RAG + Agent**; []; [M27, M28, M29, M31, M32, M33].
4. umum, tidak, gagal, tinggi, ketat, ya → **Prompt**; [fine-tuning model terbuka (LoRA), routing + cache prefiks, model kecil/cache; hindari loop panjang]; [M22, M23, M27, M38, M39, M45, M46].
5. umum, banyak_langkah, gagal, rendah, ketat, tidak → **Prompt**; [workflow tetap, bukan agent (latensi ketat), perbaiki prompt + contoh; kumpulkan data dulu (data flywheel), model kecil/cache; hindari loop panjang]; [M27, M31, M38, M39].
6. pribadi_berubah, satu_tool, cukup, tinggi, longgar, ya → **RAG**; [tool calling (workflow tetap), routing + cache prefiks]; [M27, M28, M29, M31, M45, M46].

**Kasus tepi.** Pertanyaan belum dijawab semua → tombol "lihat rekomendasi" nonaktif. Pengguna kembali dan mengubah jawaban → hitung ulang dari awal (tanpa keadaan tersisa).

### 7.4 `lab-kesiapan-produksi` — Daftar Periksa Kesiapan Produksi (2D)

**Tujuan / yang harus disadari.** Kesiapan produksi diukur dengan bukti per kelompok, dan beberapa butir adalah *penghambat* (rilis tidak boleh lanjut tanpa itu).

**Data.** 25 butir tetap (id stabil, karena disimpan di browser). Tanda ★ = penghambat.
- *Mutu* (M1–M6): ★M1 suite emas berversi dengan ≥ 1.000 soal berpasangan atau alasan tertulis bila lebih kecil (§2.3); ★M2 gerbang regresi tiga hasil di CI; M3 eval daring tersampel di produksi; M4 umpan balik 👍/👎 terhubung ke ID jejak; M5 juri model dikalibrasi terhadap label manusia (M40); M6 keluaran mentah setiap run eval disimpan.
- *Keselamatan* (S1–S5): ★S1 guardrail masuk dan keluar aktif (M43); ★S2 uji prompt injection termasuk dokumen beracun di retrieval; S3 red teaming sebelum rilis; S4 izin tool minimal dan konfirmasi untuk aksi berisiko; S5 jalur pelaporan penyalahgunaan.
- *Biaya* (B1–B4): ★B1 anggaran bulanan + peringatan 50/80/100%; B2 batas keras per kunci di gateway; B3 batas `max_tokens` dan batas langkah agent; B4 atribusi biaya per fitur di jejak.
- *Operasi* (O1–O6): ★O1 ID model tersemat dan pemeriksaan tanggal pensiun di CI (`shutdown_date`/halaman deprecations); ★O2 rencana rilis bertahap + pemicu rollback tertulis; O3 fallback antar penyedia diuji (termasuk mutu model cadangan); O4 retry hanya untuk error sementara + circuit breaker; O5 jejak per permintaan dengan konvensi OTel GenAI; O6 runbook insiden dan siapa yang dihubungi.
- *Hukum & privasi* (H1–H4): ★H1 konten log default tidak dicatat atau disamarkan, retensi dibatasi; H2 dasar pemrosesan data pribadi dan pemberitahuan ke pengguna (UU PDP, M43); H3 lisensi model, data, dan alat dicatat (termasuk lisensi non-OSI seperti Elastic-2.0); H4 ketentuan penggunaan vendor dan lokasi pemrosesan data diperiksa.

**Algoritma.** Persen kelompok = butir dicentang / butir kelompok. Status keseluruhan: semua ★ dicentang → "Siap kanari"; semua butir dicentang → "Siap rilis bertahap penuh"; selain itu "Belum siap" + daftar ★ yang belum. Simpan di `localStorage` kunci `aigen.m46.kesiapan.v1` sebagai `{versi: 1, dicentang: [id...], catatan: {id: teks}, diperbarui: ISO}`. Ekspor: Markdown (judul kelompok, `- [x]`/`- [ ]`, catatan) dan JSON yang sama dengan isi penyimpanan; impor JSON memvalidasi `versi`.

**Vektor uji.** (a) Tidak ada yang dicentang → 0% semua kelompok, "Belum siap", ★ kurang 8. (b) Delapan ★ saja (M1, M2, S1, S2, B1, O1, O2, H1) → Mutu 33,3%, Keselamatan 40%, Biaya 25%, Operasi 33,3%, Hukum 25%, total 8/25 = 32%, "Siap kanari". (c) Semua 25 → 100%, "Siap rilis bertahap penuh". (d) Semua kecuali H1 → 96%, "Belum siap", ★ kurang [H1].

**Kasus tepi.** `localStorage` tidak tersedia (mode privat) → lab tetap jalan, tampilkan "tidak tersimpan". JSON impor dengan id tak dikenal → abaikan id itu dan beri tahu.

### 7.5 `lab-perencana-capstone` — Perencana Capstone (2D)

**Tujuan / yang harus disadari.** Capstone bisa diselesaikan tanpa GPU; GPU mempercepat dan memperbesar, bukan syarat. Perkiraan compute dihitung dari rumus, bukan ditebak.

**Data.** Isi §11.2 (tiga capstone: tahapan, berkas `llm_mini`, bukti selesai, rubrik berbobot, jalur CPU/GPU). Estimator: jam = \(6ND/F\) dengan F = FLOP/s efektif. Preset F: CPU kursus 52,7 GFLOP/s (terukur §4.6, model ±2 juta parameter); H100 SXM 989 TFLOPS × MFU; A100 312 TFLOPS × MFU (puncak dari R16); MFU default 0,40, rentang 0,1–0,6. Biaya = jam × harga per jam (default H100 $4,29–4,79 dari FACTS, bisa diubah; tampilkan tanggal harga).

**Kontrol.** Pilihan capstone (A/B/C), jalur (CPU/GPU), N parameter, D token, preset perangkat, MFU, harga per jam; centang tahapan selesai; catatan bebas. Simpan di `localStorage` kunci `aigen.m46.capstone.v1` (`{versi:1, capstone, jalur, tahapSelesai:[...], N, D, perangkat, mfu, harga, catatan}`); ekspor Markdown rencana.

**Vektor uji estimator.** N 1.874.688, D 4·10⁷, F 52,7 GFLOP/s → 2,37 jam; N 124.439.808, D 2,5·10⁹, H100 MFU 0,40 (F = 3,956·10¹⁴) → 1,31 jam, biaya $5,62–6,28; sama di A100 MFU 0,40 → 4,15 jam; N 6.901.760, D 3·10⁷, F 69,9 GFLOP/s → 4,94 jam. Capstone B jalur CPU (bukan 6ND): 200 soal × (TTFT 4,09 dtk + 150 × 27,7 ms) = 8,25 dtk/soal → 27,5 menit per run (angka llama-server R39).

**Kasus tepi.** N atau D nol → "—". MFU di luar 0,1–0,6 → dibatasi. Ganti capstone → tahapan centang milik capstone lain disimpan terpisah (kunci per capstone di dalam objek).

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG sendiri; tidak ada gambar yang disalin. Spesifikasi `meta.videos` modul ini kosong, jadi tidak ada video buatan kursus yang wajib; satu storyboard opsional disertakan di akhir untuk dipakai bila orchestrator menambahkannya.

**G1 Arsitektur acuan aplikasi.** Diagram blok kiri → kanan: Pengguna → Antarmuka → **Gateway** (ikon gembok kunci API; sub-label: routing, retry, fallback, batas laju, anggaran, log) → **Orkestrasi** (loop/alur) yang bercabang ke Retrieval (indeks + embedding), Tool (API, MCP), dan Model (dua kotak: Penyedia A, Penyedia B, panah putus-putus "fallback"); Guardrail masuk/keluar mengapit Orkestrasi; Penyimpanan (riwayat, cache, versi prompt, log) di bawah; **Pemantauan** sebagai pita horizontal di dasar yang menerima garis tipis dari setiap kotak (jejak, metrik, eval daring, keluhan). Kotak model diberi warna netral dan ukuran sama dengan kotak lain (pesan visual: model hanya satu kotak). Tiga ikon petir kecil menandai lokasi tiga insiden §2.1 (penyedia/infrastruktur, telemetri, retrieval). Sitasi: "diadaptasi dari Huyen 2024 'Building A Generative AI Platform' dan Sculley dkk. 2015".

**G2 Siklus evaluasi: luring, CI, daring.** Lingkaran tiga sektor searah jarum jam: *Luring* (set emas, uji unit, analisis kesalahan) → *CI* (gerbang tiga hasil: LOLOS/RAGU/GAGAL dengan mini-diagram CI dan garis 0 dan −m) → *Daring* (sampel produksi dinilai juri, 👍/👎, keluhan, A/B, kanari) → panah balik "kasus gagal masuk set emas" berlabel **data flywheel**. Di tengah: "versi prompt + ID model + versi indeks". Angka kecil di sektor CI: "n = 200 → RAGU 69%; n = 1.000 → RAGU 12%; n ≥ ±1.700 → RAGU 0 (d 0,10, m 0,03)". Sitasi: "diadaptasi dari Yan dkk. 2024 (data flywheel)".

**G3 Jejak satu permintaan.** Diagram Gantt/waterfall dari jejak contoh §4.2: sumbu waktu 0–4.530 ms; baris `invoke_agent asisten-toko` (penuh), di bawahnya `guardrail input` 5–17, `retrieval` 17–102, `chat model-kuat` 102–1.802 (penanda TTFT di 0,41 dtk dari awal span), `execute_tool cek_ongkir` 1.802–2.032, `chat model-kuat` 2.032–4.512 (TTFT 0,38 dtk), `guardrail output` 4.512–4.527. Kotak atribut melayang untuk span chat pertama: `gen_ai.operation.name=chat`, `gen_ai.provider.name`, `gen_ai.request.model`, token 2.350/96, cache 1.800, finish `tool_call`. Pita bawah: "konten pesan: tidak dicatat (NO_CONTENT, default)". Angka ringkas: model 92,3% waktu, biaya $0,00998. Sitasi: "konvensi OpenTelemetry GenAI (semantic-conventions-genai, Development, 24 Des 2026)".

**G4 Tangga adaptasi dari prompt ke agent.** Tangga empat anak tangga naik ke kanan: Prompt → RAG → Fine-tuning → Agent. Di tiap anak tangga: "menyelesaikan" (hijau), "tidak menyelesaikan" (abu), biaya tambahan (ikon koin bertambah), modul (chip). Panah samping "naik hanya bila gerbang membuktikan anak tangga sebelumnya tidak cukup"; label "usaha ±10× per tingkat (aturan praktis Yan dkk. 2024)". Catatan bertanggal di anak tangga fine-tuning: "API fine-tuning vendor tidak tersedia untuk model terbaru, 24 Des 2026". Sitasi: Yan dkk. 2024; Anthropic 2024 "Building effective agents".

**G5 Peta peran dan keterampilan.** Matriks: baris 7 peran (peneliti, research engineer, applied engineer, infra inferensi, evaluasi, interpretability, keselamatan); kolom kelompok modul (Fondasi M02–M05, Transformer M10–M13, Skala M14–M21, Post-training M22–M25, Memakai model M26–M33, Multimodal M34–M37, Efisiensi M38–M39, Evaluasi M40, Interp M41–M42, Safety M43, Industri M44–M46). Sel berwarna 3 tingkat (inti / berguna / opsional) sesuai tabel §2.8. Kolom kanan: satu kutipan lowongan per peran (dari §2.8) dengan catatan "lowongan publik, 24 Des 2026; tanpa angka gaji". Tidak ada data dari sumber lain yang tidak dikutip.

**G6 Alur riset kecil dari pertanyaan ke laporan.** Diagram alir vertikal tujuh kotak: Pertanyaan sempit → Baseline adil → Eksperimen terkecil yang bisa membantah → Ablation satu faktor → Ulang dengan beberapa seed + interval → Tulis (termasuk hasil negatif, batasan, compute) → Rilis kode dan data. Panah balik dari "hasil negatif" ke "Pertanyaan" berlabel "tetap ditulis". Kotak samping: checklist pelaporan (Claims, Limitations, Reproducibility, Statistical Significance, Compute, Licenses) dan jalur publikasi reproduksi (TMLR → MLRC 2026 di NeurIPS 2026). Sitasi: "diadaptasi dari NeurIPS Paper Checklist, Karpathy 2019, Schulman 2020".

**Storyboard video opsional (bila orchestrator menambah `v-gerbang-regresi`; 6 adegan, ±75 detik, data dari §2.3):**
1. (10 dtk) Dua skor di layar: 80,0% vs 79,5%. Teks: "Kandidat lebih buruk? Gerbang naif berkata GAGAL."
2. (15 dtk) 1.000 run simulasi dengan kualitas sama (n 200): histogram selisih; 443 dari 1.000 run (seed 46) di bawah nol berwarna merah. Teks: "Peluang eksak 45,5% gagal palsu."
3. (15 dtk) Penghitung PR mingguan naik 1 → 20; peluang setidaknya satu merah palsu naik ke 99,9995%. Teks: "Tim berhenti percaya."
4. (15 dtk) Interval kepercayaan berpasangan muncul di sekitar tiap selisih; aturan "bukti regresi". Teks: "Gagal palsu 2,6%, tetapi regresi 3 poin lolos 72,6%."
5. (10 dtk) Tiga hasil: LOLOS/RAGU/GAGAL; slider n naik 200 → 1.000 → 2.000; RAGU menyusut 69% → 12% → 0%.
6. (10 dtk) Rumus \(n^*=4z^2d/m^2\approx1.707\). Teks: "Gerbang yang dipercaya butuh soal yang cukup."

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Empat miskonsepsi wajib

| Miskonsepsi | Mengapa salah | Bukti di modul |
|---|---|---|
| "Kalau demo bagus, produknya tinggal dirilis." | Demo menguji satu jalur bahagia; produk gagal di gateway, retrieval, infrastruktur penyedia, biaya, dan perilaku yang tidak diukur. | Tiga insiden primer §2.1; rollback GPT-4o §2.7; `lab-arsitektur-produksi-3d` skenario lonjakan (867 dari 1.486 permintaan ditolak) dan dokumen beracun (9 lolos). |
| "Fine-tuning adalah langkah pertama untuk meningkatkan mutu." | Prompt dan RAG lebih murah, lebih cepat diiterasi; fine-tuning tidak cocok untuk fakta yang berubah dan per Des 2026 tidak tersedia lewat API vendor untuk model terbaru. | §2.6, G4, `lab-pohon-keputusan` vektor 4–5. |
| "Evaluasi cukup sekali sebelum rilis." | Model vendor berubah dan pensiun; infrastruktur penyedia bisa merusak mutu tanpa perubahan bobot; set uji kecil tidak bisa mendeteksi regresi kecil. | Chen dkk. 2023 (84% → 51%); postmortem Anthropic 2025; tabel MDE §2.3; masa pemberitahuan pensiun §2.7. |
| "Menjadi peneliti berarti harus punya ribuan GPU." | Banyak pertanyaan bisa dijawab di model kecil; reproduksi dan hasil negatif diterima jalur resmi; beberapa lowongan tidak mensyaratkan pengalaman riset. | §2.8–§2.9; capstone C jalur CPU; MLRC 2026; "no research experience is required". |

### 9.2 Miskonsepsi tambahan

- "Skor kandidat lebih rendah berarti regresi." Pada n = 200 dan kualitas sama, ini terjadi 45,5% kali.
- "Gerbang CI lolos berarti kandidat setara." Bisa berarti "belum tahu": 1-gram vs 3-gram di Bahasa Mini sama-sama 31/78 tetapi 42 soal berganti (RAGU).
- "Fallback membuat sistem 100% andal." Fallback menaikkan laju sukses tetapi bisa melipatgandakan p95 (2,98 → 11,00 dtk di demo) dan mengubah mutu (model cadangan lain perilakunya).
- "Retry selalu aman." Retry pada error permanen sia-sia; retry tanpa breaker melipatgandakan beban saat penyedia sakit (3× pada r = 2); retry pada tool beraksi bisa menggandakan efek samping (butuh idempotency key).
- "Log semua prompt supaya mudah debug." Konvensi OTel GenAI sengaja default `NO_CONTENT`; konten adalah data pribadi.
- "Alias model menjamin perilaku tetap." Anthropic menjamin ID model tersemat, bukan alias kemudahan pada model lama; OpenAI menyarankan memeriksa `shutdown_date`.
- "Nol keluhan di kanari berarti aman." 0 dari 300 hanya membatasi laju keluhan di bawah ±1% (aturan tiga).
- "Alat open source pasti tetap open source dan terawat." 2025–2026: Humanloop ditutup, Helicone maintenance mode, Langfuse/Traceloop/Promptfoo berpindah pemilik (lisensi sejauh ini dinyatakan tidak berubah); Phoenix memakai Elastic-2.0 (bukan OSI).

### 9.3 Tips debugging

1. **Gerbang "merah acak":** hitung b, c, n dan CI berpasangan; bila CI memuat 0 dan −m, masalahnya ukuran sampel, bukan kode. Jangan menaikkan toleransi diam-diam.
2. **Skor turun setelah tidak ada perubahan kode:** periksa ID model (alias berpindah?), versi juri, versi indeks, dan halaman status/deprecations penyedia; jalankan ulang baseline lama dari keluaran tersimpan.
3. **Seri skor di pilihan ganda:** aturan "indeks pertama menang" diam-diam memihak jawaban benar bila jawaban benar selalu di indeks 0. Prototipe M46 menghitung seri sebagai salah.
4. **Jejak tidak muncul:** OTel SDK tanpa span processor tidak mengekspor apa pun; span anak tanpa `context=set_span_in_context(induk)` menjadi akar baru.
5. **Urutan span aneh:** exporter mengembalikan urutan selesai; urutkan menurut `start_time`.
6. **Biaya melonjak:** kelompokkan jejak menurut fitur dan `gen_ai.usage.*`; cari loop agent tanpa batas langkah, retry tanpa breaker, riwayat percakapan yang tidak dipangkas, cache prefiks yang tidak kena (prefiks berubah tiap permintaan).
7. **Latensi ekor tinggi saat penyedia sakit:** cek timeout per percobaan dan keadaan breaker; half-open harus satu percobaan.
8. **Gateway mencurigakan:** setelah insiden rantai pasok, rotasi semua kunci yang pernah ada di lingkungan gateway; sematkan versi dan hash (`uv pip install --require-hashes`).
9. **Windows:** cetak teks non-ASCII dari Python dengan `PYTHONIOENCODING=utf-8` (FACTS §1); `python -I` mengabaikan variabel itu, pakai `sys.stdout.reconfigure(encoding="utf-8")`.

## 10. Bank soal kuis

Format: opsi diindeks 0–3; "Jawaban" = indeks 0-based. Soal 1, 2, 4, 5, 6, 11 adalah soal hitungan.

1. Gerbang regresi membandingkan dasar dan kandidat pada n = 200 soal yang sama, dengan laju diskordan d = 0,10. Kira-kira berapa selisih teramati minimal agar tertandai sebagai regresi pada keyakinan 95%?
   - (0) ±1,0 poin
   - (1) ±2,2 poin
   - (2) ±4,4 poin
   - (3) ±8,8 poin
   Jawaban: 2. Penjelasan: SE ≈ √(d/n) = √(0,10/200) = 0,0224; ambang = 1,96 × 0,0224 ≈ 0,044 = 4,4 poin. Regresi sejati 3 poin sering lolos.

2. Gerbang dengan peluang gagal palsu 5% per run dijalankan pada 20 pull request yang tidak mengubah mutu. Berapa peluang setidaknya satu gagal palsu?
   - (0) 5%
   - (1) 36%
   - (2) 64%
   - (3) 100%
   Jawaban: 2. Penjelasan: 1 − 0,95²⁰ = 0,642. Gagal palsu menumpuk; tim yang sering melihat merah palsu belajar mengabaikan gerbang.

3. Dasar dan kandidat sebenarnya sama baik (n = 200, akurasi 0,80, d = 0,10). Gerbang naif menolak bila skor kandidat lebih rendah sedikit pun. Seberapa sering gerbang ini gagal palsu?
   - (0) ±2,5%
   - (1) ±15%
   - (2) ±45%
   - (3) ±95%
   Jawaban: 2. Penjelasan: Peluang eksaknya 45,5% (sisanya seri atau kandidat lebih tinggi). Gerbang naif hampir seperti lempar koin.

4. Penyedia model mati total. Gateway mengulang setiap panggilan maksimal 2 kali tanpa circuit breaker. Berapa kali lipat beban ke penyedia itu dibanding tanpa retry?
   - (0) 1×
   - (1) 1,5×
   - (2) 2×
   - (3) 3×
   Jawaban: 3. Penjelasan: Percobaan harapan = (1 − f^(r+1))/(1 − f); untuk f → 1 hasilnya r + 1 = 3. Itulah badai retry; breaker menghentikannya.

5. Aplikasi melayani 1.000.000 permintaan/bulan, masing-masing 3.000 token masuk dan 500 token keluar, dengan harga $4 (masuk) dan $20 (keluar) per 1 juta token, tanpa cache. Berapa biaya bulanan?
   - (0) $2.200
   - (1) $11.000
   - (2) $22.000
   - (3) $220.000
   Jawaban: 2. Penjelasan: Per permintaan 3.000 × 4/10⁶ + 500 × 20/10⁶ = $0,012 + $0,010 = $0,022; × 10⁶ = $22.000.

6. Kanari menerima 300 permintaan tanpa satu keluhan pun. Berapa kira-kira batas atas 95% laju keluhan sebenarnya?
   - (0) 0,1%
   - (1) 0,3%
   - (2) 1%
   - (3) 3%
   Jawaban: 2. Penjelasan: Aturan tiga: 3/n = 3/300 = 1% (eksak 1 − 0,05^(1/300) = 0,99%). Nol keluhan pada sampel kecil bukan bukti aman.

7. Pada 78 soal, 1-gram dan 3-gram sama-sama benar 31 soal, tetapi 21 soal hanya benar di dasar dan 21 hanya benar di kandidat. Apa keputusan gerbang tiga hasil (margin 0,03)?
   - (0) LOLOS, karena akurasinya sama
   - (1) GAGAL, karena banyak soal berubah
   - (2) RAGU, karena CI [−0,164; +0,164] memuat 0 dan −0,03
   - (3) Tidak bisa dihitung tanpa McNemar
   Jawaban: 2. Penjelasan: Selisih 0 tetapi SE 0,084. "Tidak terbukti lebih buruk" tidak sama dengan "terbukti setara"; butuh lebih banyak soal.

8. Menurut konvensi OpenTelemetry GenAI per Desember 2026, apa perilaku default instrumentasi terhadap isi prompt dan jawaban?
   - (0) Semua prompt dan jawaban dicatat di atribut span
   - (1) Hanya prompt yang dicatat
   - (2) Tidak dicatat kecuali pengguna mengaktifkan opt-in (`NO_CONTENT` adalah default)
   - (3) Dicatat tetapi wajib dienkripsi
   Jawaban: 2. Penjelasan: Konten dianggap sensitif dan besar; opsi `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` default `NO_CONTENT`.

9. Asisten internal harus menjawab dari dokumen perusahaan yang diperbarui setiap minggu; prompt yang baik pun gagal karena pengetahuannya tidak ada di model. Langkah berikut yang paling tepat?
   - (0) Fine-tuning ulang setiap minggu
   - (1) RAG atas dokumen itu, dengan gerbang evaluasi
   - (2) Langsung membangun agent multi-langkah
   - (3) Pindah ke model yang lebih besar
   Jawaban: 1. Penjelasan: Pengetahuan pribadi yang sering berubah adalah kasus RAG; fine-tuning tidak cocok untuk fakta yang berubah dan agent menambah biaya tanpa menyelesaikan masalah pengetahuan.

10. Menurut dokumentasi Anthropic (Des 2026), apa arti ID model seperti `claude-opus-5-6`?
   - (0) ID itu menunjuk versi tersemat; model di baliknya tidak berubah selama ID hidup
   - (1) Alias yang otomatis pindah ke snapshot terbaru
   - (2) ID sementara yang wajib diberi akhiran tanggal di produksi
   - (3) Model yang bisa dipensiunkan tanpa pemberitahuan
   Jawaban: 0. Penjelasan: Sejak generasi 4.6 ID tidak bertanggal dan tiap ID = versi tersemat; model publik diberi pemberitahuan minimal 60 hari sebelum pensiun.

11. Untuk mendeteksi kenaikan laju keluhan 0,5% → 1,0% (satu sisi, α 0,05, power 80%), kanari 5% butuh ±1.711 permintaan. Dengan 100.000 permintaan per hari, berapa lama kanari harus berjalan?
   - (0) ±8 jam
   - (1) ±3,4 hari
   - (2) ±2 minggu
   - (3) ±10 menit
   Jawaban: 0. Penjelasan: Kanari menerima 5% × 100.000 = 5.000 permintaan/hari; 1.711/5.000 = 0,34 hari ≈ 8 jam.

12. Menurut call for reproducibility NeurIPS 2026 (bermitra dengan MLRC), hasil reproduksi mana yang diterima?
   - (0) Hanya konfirmasi positif
   - (1) Hanya reproduksi paper yang merilis kode
   - (2) Konfirmasi positif, replikasi parsial, dan kegagalan mereproduksi
   - (3) Hanya dari laboratorium dengan klaster GPU besar
   Jawaban: 2. Penjelasan: Call itu menyebut "positive confirmations of prior results, partial replications, and failures to reproduce", asal reproduksibilitas adalah fokusnya; makalah harus diterima TMLR lebih dulu.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan praktik

1. **Kalibrasi gerbang sendiri.** Ambil dua versi prompt pada tugas milikmu (atau dua model n-gram Bahasa Mini). Jalankan ≥ 200 soal yang sama, hitung b, c, selisih, CI berpasangan, dan keputusan tiga hasil. Lalu hitung \(n^*=4z^2d/m^2\) dari d teramati dan m pilihanmu. Keluaran yang diharapkan: tabel keputusan + angka n* (contoh d 0,10, m 0,03 → ±1.707).
2. **Gateway yang tahan banting.** Ubah `gateway_mini.py`: timeout 2 dtk, backoff dengan jitter acak (pakai `Rng`), dan idempotency key untuk tool. Bandingkan p95 fase "A mati" dengan versi asli (11,00 dtk) dan versi half-open naif (27,40 dtk). Tulis satu paragraf: mengapa laju sukses sama tetapi ekor latensi berbeda.
3. **Jejak + biaya per fitur.** Instrumentasi pipeline RAG mini (M29 `rag.py`) dengan span OTel GenAI seperti `jejak_contoh.py`; tambahkan atribut `app.fitur`; buat laporan biaya per 1.000 permintaan per fitur dari span yang diekspor. Pastikan `NO_CONTENT` dan redaksi PII aktif.

### 11.2 Rancangan berkas milik modul

| Berkas | Tujuan | Antarmuka | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|---|
| `code/gateway_mini.py` | routing, retry + backoff, fallback, circuit breaker tiga keadaan, token bucket, anggaran, log JSON per permintaan dengan penyedia tiruan | `FakeProvider(name, model, latency_ms, fail_rate, price_in, price_out, max_ctx, seed)`, `Breaker`, `TokenBucket(capacity, refill_per_s)`, `Gateway(providers, routes, max_retries=2, timeout_ms=8000, budget_usd=5.0).handle(rid, task)`; `main()` tiga fase | `[dijalankan]` ±0,1 dtk, deterministik (`llm_mini.rng.Rng`) | tabel §2.2 / §4.1 (sukses 60/60 tiap fase; p95 2,98 / 11,00 / 2,76 dtk; biaya total $1,2423) |
| `code/jejak_contoh.py` | jejak satu permintaan RAG + tool: pelacak mini lalu OTel SDK | `MiniTracer.start/work/end`, `run_request(t, user_msg)`, `redact(text)`, `FixedIds(IdGenerator)` | `[dijalankan]` ±1 dtk; butuh `opentelemetry-sdk` 1.46.2 (sudah di venv) | keluaran §4.2 (7 span, 4.530 ms, 92,3% di model, $0,00998) |
| `project/tests/test_eval_gate.py` | gerbang evaluasi berpasangan dengan interval kepercayaan sebagai uji pytest pada model mini | `gate3(cand, base, margin=0.03, z=1.959964)` dan `gate3_counts(n, b, c, ...)` lokal; memakai `llm_mini.eval.paired_diff` (M40) dan `llm_mini.bahasa_mini` (Fase 0B); tes: identik → LOLOS, bug pemotongan → GAGAL, 1-gram → RAGU, 10 vektor keputusan, gagal palsu terkendali (18 vs 443 dari 1.000, seed 46) | `[dijalankan]` (prototipe: 14 passed in 1,99 s) | semua lulus; bila `eval.py` M40 memakai konvensi arah selisih lain, sesuaikan pemanggilan, bukan angka uji |
| `project/capstone/README.md` | tiga capstone: tahapan, berkas `llm_mini`, bukti selesai, rubrik, kebutuhan compute CPU/GPU | dokumen Markdown (isi di bawah) | tidak ada kode; angka compute dari §4.6 dan §7.5 | — |

**Catatan builder untuk `test_eval_gate.py`.** Model mini = n-gram add-k (k 0,01) Bahasa Mini v1 pada `corpus(20000, 1)`; 78 soal sama dengan M40 (18 fakta dunia, 30 salin dengan `Rng(5)`, 30 aturan dengan `Rng(6)`), skor = log p kalimat penuh, **seri dihitung salah**. Angka acuan prototipe: dasar 3-gram 31/78; 3-gram korpus seed 3 33/78 (b 0, c 2); 2-gram 24/78 (b 7, c 0); 1-gram 31/78 (b 21, c 21); 3-gram bug pemotongan 15/78 (b 26, c 10). Uji integrasi sebaiknya menegaskan **keputusan**, bukan hitungan persis, karena adaptor n-gram di `eval.py` M40 bisa berbeda rinciannya; vektor keputusan dan uji gagal palsu (murni statistik + RNG) boleh ditegaskan persis. Peringatan yang ditemukan: dengan 418 soal (200 salin + 200 aturan), dasar 3-gram hanya 79/418 dan 1-gram justru 151/418, karena n-gram bias pada soal salin; komposisi soal harus mengukur hal yang penting, dan ini bahan diskusi bagus di halaman.

### 11.3 Isi rancangan `project/capstone/README.md`

Rubrik di bawah adalah **rancangan kursus** (bukan standar eksternal). Skala tiap kriteria: 1 = belum ada bukti; 2 = ada, tetapi tanpa angka atau tanpa interval; 3 = lengkap dengan angka dan interval kepercayaan; 4 = level 3 + analisis kegagalan + reproduksi dengan satu perintah. Nilai = Σ bobot × (level/4).

**Capstone A — GPT mini Bahasa Indonesia, dari tokenizer sampai server.**
- Tahapan: (A1) data: subset FineWeb-2 `ind_Latn` (ODC-By; total 60,26 miliar kata, R15) lewat streaming `datasets`, dedup + filter dengan `data.py` (M15), datasheet + lisensi; (A2) tokenizer BPE `tokenizer.py` (M06), vocab 8.192 (CPU) atau 32.768 (GPU), bandingkan token per kata dengan o200k; (A3) model `model.py` (M13) preset llama (`rope.py` M11, `blocks.py` M12); (A4) training `train.py` (M13) dengan kurva loss train/val; (A5) evaluasi `eval.py` (M40): perplexity + 50–200 soal pilihan ganda Bahasa Indonesia buatan sendiri, Wilson CI, pembanding n-gram; (A6) generasi `generate.py` (M26) + kuantisasi int8 `quantize.py` (M38), gerbang tiga hasil fp32 vs int8; (A7) serving `serve.py` (M39) + `gateway_mini.py` + jejak. Opsional: SFT `sft.py` + `chat_template.py` (M22), LoRA `lora.py` (M23), `train_ddp.py` (M16) untuk multi-GPU.
- Bukti selesai: grafik loss, tabel eval ber-CI, 10 sampel teks dengan seed, endpoint streaming berjalan, laporan 2–4 halaman.
- Compute: jalur CPU ±2,4 jam (1,87 juta parameter, 40 juta token, 4.686 token/dtk terukur di mesin kursus; pembaca yang menjalankan, bukan agent); jalur GPU 124M parameter, 2,5 miliar token: ±1,31 jam di 1×H100 (MFU 40%; $5,62–6,28 pada harga Des 2026) atau ±4,15 jam di 1×A100. Pembanding publik bertanggal: llm.c 124M ±90 menit ±$20 di 8×A100 (2024-05-28); nanochat "time to GPT-2" 1,65 jam di 8×H100 (Mar 2026, ±$48).
- Rubrik (100): kebenaran pipeline 25 · evaluasi & statistik 20 · reproduksibilitas (seed, konfigurasi, satu perintah) 15 · laporan compute & efisiensi 10 · serving & operasi 15 · laporan & kejujuran (batasan, hasil negatif) 15.

**Capstone B — Asisten RAG + agent dengan evaluasi dan pengaman.**
- Tahapan: (B1) spesifikasi + 200 soal uji berlabel (jawaban acuan + sumber), termasuk ±20 pertanyaan yang tidak terjawab dari korpus (uji abstain, M30) dan dokumen beracun buatan sendiri untuk uji injection (M43, sudut pertahanan); korpus: aset fiktif `korpus-mini-id` "Kota Arunika" (M28–M29) atau dokumen sendiri berlisensi jelas; (B2) retrieval `retrieval.py` (M28) + `rag.py` (M29): chunking, embedding granite-97m di CPU, hibrida BM25; (B3) tool + agent: `tools.py` (M31), `agent.py` (M32) dengan batas langkah, `harness.py` (M33) opsional, `context_budget.py` (M27); (B4) guardrail `guardrail.py` (M43) masuk/keluar, sitasi wajib; (B5) eval `eval.py` (M40) + gerbang tiga hasil di CI, kalibrasi `calibration.py` (M30), juri model dikalibrasi terhadap label manusia bila dipakai; (B6) observability: jejak OTel GenAI per permintaan, biaya `cost.py` (M45), laporan mingguan; (B7) gateway (routing hemat/kuat, fallback), versi prompt, kanari simulasi, uji rollback, `serve.py` (M39).
- Bukti selesai: laporan eval ber-CI (sebelum/sesudah tiap perubahan), 3 jejak contoh, biaya per 1.000 permintaan, ekspor `lab-kesiapan-produksi` dengan semua butir ★ dicentang, catatan insiden simulasi (penyedia mati, dokumen beracun).
- Compute: jalur CPU dengan llama.cpp `llama-server` + Qwen3-0.6B Q4_0 (R39: TTFT 4,09 dtk untuk prompt 794 token, TPOT 27,7 ms) → ±8,25 dtk/soal, ±27,5 menit per run 200 soal (±55 menit dasar + kandidat). Jalur GPU: mesin inferensi seperti vLLM dengan model terbuka lebih besar, atau API: 200 soal × (1.000 token masuk, 200 keluar) ≈ $0,04 dengan Haiku 5.5 atau $1,60 dengan Opus 5.6 per run (harga 24 Des 2026).
- Rubrik (100): mutu jawaban & evaluasi 25 · keselamatan & guardrail 20 · observability & biaya 15 · rilis & keandalan (gateway, rollback) 15 · desain & kode 10 · laporan 15.

**Capstone C — Riset interpretability pada model kecil, laporan bergaya paper.**
- Contoh pertanyaan (pilih satu, atau buat sendiri yang sama sempitnya): (1) apakah stories260K punya induction head dan seberapa besar efek ablasinya pada menyalin nama tokoh; (2) fitur SAE publik GPT-2 small lapis 8 (`jbloom/GPT2-Small-SAEs-Reformatted`, MIT; R42) mana yang mewakili "nama orang", dan apakah steering dengan fitur itu mengubah keluaran lebih dari arah acak; (3) pada model mini Bahasa Mini yang dilatih pembaca, kapan aturan T6 (penjumlahan) dipelajari dibanding fakta dunia T5.
- Tahapan: (C1) pertanyaan + hipotesis + prediksi yang bisa dibantah, ditulis sebelum eksperimen; (C2) baseline adil (probe linear, ablasi acak, arah steering acak); (C3) eksperimen dengan `hooks.py` (M41) dan `sae.py` (M42) atau SAE publik, venv terpisah untuk TransformerLens/SAELens (FACTS §2); (C4) kontrol dan ablation satu faktor; (C5) statistik: bootstrap CI atas himpunan prompt (`eval.py`), beberapa seed; (C6) laporan 4–8 halaman bergaya paper: abstrak, metode, hasil, batasan, hasil negatif, compute, lisensi (subset NeurIPS Paper Checklist); (C7) rilis kode yang mereproduksi semua angka dengan satu perintah.
- Compute: jalur CPU cukup (stories260K berjalan di browser dan Python; GPT-2 small + SAE publik diuji ujung ke ujung di CPU oleh R42). Jalur GPU: melatih SAE sendiri pada GPT-2 small, 10⁸ token, d 768, 24.576 latent: ±4,75·10¹⁶ FLOP → ±8,5 menit di 1×A100 pada MFU 30%, belum termasuk I/O (estimasi).
- Rubrik (100): pertanyaan & hipotesis 15 · metode & baseline 20 · kontrol & ablation 15 · statistik & reproduksibilitas 20 · penulisan & hasil negatif 20 · etika & lisensi 10.

**Untuk semua capstone:** catat tanggal, versi paket, dan ID model; simpan keluaran mentah; isi bagian "batasan" dan "yang tidak berhasil"; jangan mengklaim lebih dari yang diukur.

## 12. Video YouTube terverifikasi

Semua lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playability OK). Transkrip tidak bisa diambil (YouTube meminta PO token), jadi bukti berasal dari judul, deskripsi, dan chapter. Enam video utama, dua cadangan.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| qBHfQT3YtyY | Lessons From A Year Building With LLMs | AI Engineer | 35:20 | 2024-07-19 | EN | `s-arsitektur-aplikasi`, `s-evaluasi-di-ci`, `s-keputusan-adaptasi` | keynote penutup AI Engineer World's Fair 2024 oleh enam penulis "What We've Learned From A Year of Building with LLMs", sumber primer modul ini (pin model, eval, data flywheel) | chapter: 03:22 Strategic: Bryan Bischof & Charles Frye; 14:47 Operational: Hamel Husain & Jason Liu; 23:51 Tactical: Eugene Yan & Shreya Shankar (embed: ya) |
| BsWxPI9UM4c | Why AI evals are the hottest new skill for product builders \| Hamel Husain & Shreya Shankar | Lenny's Podcast | 1:46:33 | 2025-09-25 | EN | `s-evaluasi-di-ci`, `s-observability-llm` | membaca jejak nyata sebelum menulis eval, jumlah eval yang dibutuhkan, miskonsepsi eval | chapter: (01:05:09) How many evals you actually need; (1:15:15) Why dogfooding isn't enough for most AI products; (01:24:13) Common misconceptions around evals (embed: ya) |
| 98o_L3jlixw | AI Engineering with Chip Huyen | The Pragmatic Engineer | 1:14:44 | 2025-02-05 | EN | `s-keputusan-adaptasi`, `s-karier` | penulis buku *AI Engineering* (O'Reilly) membahas mengapa fine-tuning biasanya bukan langkah pertama dan tantangan evaluasi | deskripsi: "Why fine-tuning is usually not a tactic you'll want (or need) to use", "The challenges of LLM evals"; penanda waktu (25:28) masalah fine-tuning, (37:04) tantangan mengevaluasi sistem AI (embed: ya) |
| ZnJGe97Rn5o | Instrumenting AI-Native Applications: OpenTelemetry Semantic Conventions for GenAI - Jesús Espino | The Linux Foundation | 35:16 | 2026-12-14 | EN | `s-observability-llm` | ceramah paling baru tentang konvensi semantik OTel GenAI, sesuai keadaan repo Desember 2026 | judul dan kanal resmi Linux Foundation; tanpa chapter (embed: ya). Isi tidak bisa dicek per menit: tampilkan sebagai bacaan lanjut, bukan sumber angka |
| l8pRSuU81PU | Let's reproduce GPT-2 (124M) | Andrej Karpathy | 4:01:26 | 2024-06-09 | EN | `s-meneliti`, `s-capstone` (A) | contoh reproduksi model publik dari nol sampai training, cocok untuk capstone A dan latihan reproduksi | chapter: 00:13:47 SECTION 1: implementing the GPT-2 nn.Module; 00:28:08 loading the huggingface/GPT-2 parameters; 00:56:42 optimization loop: overfit a single batch (embed: ya) |
| 0704iLc55Fs | An Introduction to Mechanistic Interpretability – Neel Nanda \| IASEAI 2025 | International Association for Safe & Ethical AI | 25:12 | 2025-08-12 | EN | `s-capstone` (C), `s-karier` | pengantar ringkas interpretability mekanistik oleh peneliti Google DeepMind; pemanasan capstone C | deskripsi: "accessible overview of mechanistic interpretability" (embed: ya) |
| JuoVZkPBiKk | Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 1: Overview, Tokenization | Stanford Online | 1:19:22 | 2026-04-14 | EN | `s-karier` (jalur belajar lanjut) — cadangan | kuliah pembuka CS336 2026, kurikulum pembanding yang disebut spesifikasi | judul; embed: **tidak** → tautan keluar |
| 92oGRCC8ktA | How OpenTelemetry Helps Generative AI - Phillip Carter, Honeycomb | CNCF [Cloud Native Computing Foundation] | 24:08 | 2024-07-12 | EN | `s-observability-llm` — cadangan | latar belakang mengapa OTel untuk GenAI; nama atribut sejak itu berubah (lihat §2.4) | judul dan kanal resmi CNCF (embed: ya) |

Kandidat yang lolos verifikasi tetapi tidak dipilih: `tng20xPUpWg` (Chip Huyen, "AI Engineering Anti-patterns", Optimized AI Conference, 31:57, 2025-05-15; kanal kecil, tanpa chapter) dan `JoAxZsdw_3w` (DeepLearningAI, "Carrying Out Error Analysis (C3W2L01)", 2017; relevan untuk analisis kesalahan tetapi bukan LLM).

## 13. Referensi

### Paper dan laporan
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS 2015. https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html [dicek]
- Shankar, S., Garcia, R., Hellerstein, J. M., Parameswaran, A. G. (2022). *Operationalizing Machine Learning: An Interview Study*. arXiv 2209.09125. https://arxiv.org/abs/2209.09125 [dicek]
- Shankar, S., Zamfirescu-Pereira, J. D., Hartmann, B., Parameswaran, A. G., Arawjo, I. (2024). *Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences*. arXiv 2404.12272. https://arxiv.org/abs/2404.12272 [dicek: metadata]
- Chen, L., Zaharia, M., Zou, J. (2023). *How is ChatGPT's behavior changing over time?* arXiv 2307.09009 (v3, 31 Okt 2023). https://arxiv.org/abs/2307.09009 [dicek]
- Chen, L., Zaharia, M., Zou, J. (2023). *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance*. arXiv 2305.05176. https://arxiv.org/abs/2305.05176 [dicek]
- Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., dkk. (2024). *RouteLLM: Learning to Route LLMs with Preference Data*. arXiv 2406.18665. https://arxiv.org/abs/2406.18665 [dicek]
- Miller, E. (2024). *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*. arXiv 2411.00640. https://arxiv.org/abs/2411.00640 [dicek: metadata; isi dipakai via M40]
- Bowyer, S., Aitchison, L., Ivanova, D. R. (2025). *Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints*. ICML 2025 (Spotlight Position). arXiv 2503.01747. https://arxiv.org/abs/2503.01747 [dicek: metadata]
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., Fritz, M. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv 2302.12173. https://arxiv.org/abs/2302.12173 [dicek: metadata]
- Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d'Alché-Buc, F., dkk. (2020/2021). *Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)*. JMLR. arXiv 2003.12206. https://arxiv.org/abs/2003.12206 [dicek: metadata]
- Dodge, J., Gururangan, S., Card, D., Schwartz, R., Smith, N. A. (2019). *Show Your Work: Improved Reporting of Experimental Results*. arXiv 1909.03004. https://arxiv.org/abs/1909.03004 [dicek: metadata]
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. (2018). *Deep Reinforcement Learning that Matters*. AAAI 2018. arXiv 1709.06560. https://arxiv.org/abs/1709.06560 [dicek: metadata]
- Bouthillier, X., Delaunay, P., Bronzi, M., dkk. (2021). *Accounting for Variance in Machine Learning Benchmarks*. MLSys 2021. arXiv 2103.03098. https://arxiv.org/abs/2103.03098 [dicek: metadata]
- Lipton, Z. C., Steinhardt, J. (2018). *Troubling Trends in Machine Learning Scholarship*. ICML 2018 Debates. arXiv 1807.03341. https://arxiv.org/abs/1807.03341 [dicek: metadata]
- Keshav, S. (2007). *How to Read a Paper*. ACM SIGCOMM Computer Communication Review 37(3). http://ccr.sigcomm.org/online/files/p83-keshavA.pdf [dicek]

### Tulisan praktisi dan buku
- Yan, E., Bischof, B., Frye, C., Husain, H., Liu, J., Shankar, S. (8 Jun 2024). *What We've Learned From A Year of Building with LLMs* (Applied LLMs; juga terbit di O'Reilly Radar tiga bagian). https://applied-llms.org/ [dicek]
- Huyen, C. (25 Jul 2024). *Building A Generative AI Platform*. https://huyenchip.com/2024/07/25/genai-platform.html [dicek]
- Huyen, C. *AI Engineering: Building Applications with Foundation Models*. O'Reilly; edisi digital Des 2024, cetak ±Jan 2025 (tanggal antar penjual berbeda), ISBN cetak 9781098166304. https://www.oreilly.com/library/view/ai-engineering/9781098166298/ [tanggal dari pencarian; halaman tidak terbaca]
- Anthropic (19 Des 2024). *Building effective agents*. https://www.anthropic.com/engineering/building-effective-agents [dicek]
- Karpathy, A. (25 Apr 2019). *A Recipe for Training Neural Networks*. https://karpathy.github.io/2019/04/25/recipe/ [dicek]
- Schulman, J. (24 Jan 2020). *An Opinionated Guide to ML Research*. http://joschu.net/blog/opinionated-guide-ml-research.html [dicek]

### Postmortem dan pengumuman primer
- Anthropic (17 Sep 2025). *A postmortem of three recent issues*. https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues [dicek]
- OpenAI (2 Mei 2025). *Expanding on what we missed with sycophancy*. https://openai.com/index/expanding-on-sycophancy/ [dicek]
- OpenAI Status (Des 2024). *API, ChatGPT & Sora Facing Issues — write-up*. https://status.openai.com/incidents/ctrsv3lwd797/write-up [dicek]
- ClickHouse / Langfuse (Jan 2026). https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability ; https://langfuse.com/blog/joining-clickhouse [dicek: blog Langfuse]
- OpenAI (9 Mar 2026). *OpenAI to acquire Promptfoo*. https://openai.com/index/openai-to-acquire-promptfoo/ [dicek]
- Traceloop (Mar 2026). *Traceloop is joining ServiceNow*. https://www.traceloop.com/blog/traceloop-is-joining-servicenow [dicek]
- Mintlify (3 Mar 2026). *Mintlify acquires Helicone*. https://www.mintlify.com/blog/mintlify-acquires-helicone [dicek]
- PyPA Advisory Database. *PYSEC-2026-2 (litellm)*. https://github.com/pypa/advisory-database/blob/main/vulns/litellm/PYSEC-2026-2.yaml [dicek]

### Dokumentasi resmi (dibuka 24 Des 2026)
- Anthropic, *Model deprecations*: https://platform.claude.com/docs/en/about-claude/model-deprecations [dicek]
- Anthropic, *Model IDs and versioning*: https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions [dicek]
- OpenAI, *Deprecations*: https://developers.openai.com/api/docs/deprecations [dicek]
- Google, *Gemini deprecations*: https://aistudio.google.com/docs/deprecations [dicek lewat WebFetch]
- OpenTelemetry GenAI semantic conventions: https://github.com/open-telemetry/semantic-conventions-genai (README, docs/README.md, docs/gen-ai/client-inference.md, registry/spans/*) [dicek]
- OpenTelemetry Python SDK: https://opentelemetry-python.readthedocs.io/ [signature dari paket terpasang]
- NeurIPS Paper Checklist: https://neurips.cc/public/guides/PaperChecklist [dicek]; NeurIPS 2026 Call for Reproducibility: https://neurips.cc/Conferences/2026/CallForReproducibility [dicek]
- Stanford CS336 *Language Modeling from Scratch* (jalur belajar lanjut, pembanding kurikulum): https://cs336.stanford.edu/ [dicek: judul halaman, 24 Des 2026; jalur `/spring2026/` 404, jadi tautkan halaman induk]
- LiteLLM docs (Rust gateway): https://docs.litellm.ai/docs/proxy/rust_gateway [halaman ber-JavaScript, isi tidak terbaca; status Beta hanya dari ringkasan pencarian]
- Papan lowongan (API publik): https://boards-api.greenhouse.io/v1/boards/anthropic/jobs ; https://api.ashbyhq.com/posting-api/job-board/openai [dicek]

### Repositori
- https://github.com/BerriAI/litellm · https://github.com/Portkey-AI/gateway · https://github.com/theagentrouter/agent-router · https://github.com/langfuse/langfuse · https://github.com/Arize-ai/phoenix · https://github.com/traceloop/openllmetry · https://github.com/promptfoo/promptfoo · https://github.com/UKGovernmentBEIS/inspect_ai · https://github.com/karpathy/nanochat [dicek lewat GitHub API: lisensi, status arsip, push terakhir]

### Cara membaca paper terpenting
- **Sculley dkk. 2015.** Baca dulu gambar "kode ML adalah kotak kecil" dan daftar jenis utang (entanglement/CACE, feedback loop tersembunyi, konsumen tak terdeklarasi, utang konfigurasi). Untuk tiap jenis, cari padanannya di aplikasi LLM: prompt yang dipakai banyak fitur, juri model yang juga dipakai sebagai guardrail, ID model di berkas konfigurasi. Abaikan contoh spesifik sistem iklan 2015.
- **Shankar dkk. 2022.** Paper wawancara, bukan eksperimen: baca bagian "three Vs" (velocity, validation, versioning) dan daftar anti-pattern. Pertanyaan saat membaca: mana yang lebih parah pada LLM (versioning prompt + model vendor) dan mana yang lebih ringan (tidak melatih model sendiri).
- **Chen, Zaharia, Zou 2023.** Baca abstrak dan satu tugas (bilangan prima) dengan teliti, lalu bagian metode: dua snapshot, prompt yang sama, metrik yang sama. Pelajaran metodologisnya: simpan baseline keluaran lama; tanpa itu pergeseran tidak bisa dibuktikan. Menurut abstraknya sendiri, sebagian pergeseran dijelaskan oleh menurunnya kepatuhan pada instruksi (termasuk chain-of-thought) dan lebih banyak kesalahan format pada kode; jadi "model memburuk" perlu dirinci per jenis tugas.
- **Pineau dkk. 2020/2021.** Laporan program reproduksibilitas NeurIPS 2019: baca checklist dan statistik keikutsertaan; hubungkan dengan NeurIPS Paper Checklist versi sekarang dan jalur MLRC 2026.
- **Miller 2024** (milik M40): untuk modul ini cukup bagian uji berpasangan dan ukuran sampel; itulah fondasi rumus gerbang §2.3.

## 14. Glosarium modul

### Istilah milik modul ini (`meta.terms`)
- **LLMOps**: praktik membangun, menguji, merilis, mengamati, dan memperbaiki aplikasi berbasis model bahasa secara berulang di produksi; mewarisi MLOps dengan tambahan model milik vendor yang bisa berubah atau pensiun, keluaran teks bebas yang sulit diukur, dan biaya per token.
- **Gateway LLM**: lapisan di antara aplikasi dan penyedia model yang menyatukan API, memilih model, mengulang dan mengalihkan panggilan gagal, membatasi laju dan anggaran, menyimpan kunci API, dan mencatat setiap panggilan.
- **Gerbang regresi**: langkah otomatis di CI yang menjalankan kumpulan uji pada versi kandidat dan dasar, lalu memutuskan LOLOS/RAGU/GAGAL berdasarkan selisih berpasangan dan interval kepercayaannya.
- **Tracing**: pencatatan satu permintaan sebagai pohon span (trace_id bersama, span_id, induk, waktu, atribut, status) sehingga perjalanan permintaan melewati gateway, retrieval, model, dan tool bisa ditelusuri.
- **Observability LLM**: kemampuan menjawab "apa yang terjadi pada permintaan ini dan mengapa" dari jejak, metrik (latensi, token, biaya, error), log, dan sinyal mutu (eval daring, umpan balik, keluhan).
- **Rollback**: kembali ke versi terakhir yang baik (prompt, konfigurasi, atau model) dengan pemicu yang ditulis sebelum rilis.
- **Rilis bertahap**: membuka perubahan ke sebagian kecil lalu lintas dulu (shadow → kanari → 25% → 50% → 100%) sambil membandingkan metrik dengan kontrol, dan hanya naik setelah ukuran sampel yang dihitung tercapai.
- **Data flywheel**: putaran di mana eval dan umpan balik pengguna menghasilkan data berlabel (termasuk kasus gagal produksi) yang memperbaiki versi berikutnya (Yan dkk. 2024).
- **Versi prompt**: prompt sebagai artefak rilis yang tidak bisa diubah: nama, nomor versi, hash isi, model dan parameter pasangannya, hasil gerbang; dicatat di jejak sebagai `gen_ai.prompt.name`/`gen_ai.prompt.version`.
- **Rubrik capstone**: daftar kriteria berbobot dengan deskripsi tingkat (1–4) dan bukti yang harus diserahkan, untuk menilai capstone secara jujur.
- **Reproduksi paper**: menjalankan ulang klaim sebuah paper dari kode atau deskripsinya untuk memeriksa apakah angka dan kesimpulannya bertahan, lalu melaporkan hasilnya apa adanya, termasuk bila gagal.

### Istilah tambahan (tidak dimiliki modul lain)
- **Circuit breaker**: pengaman tiga keadaan (closed → open → half-open) yang berhenti memanggil penyedia yang terus gagal selama masa tunggu, lalu mencoba satu permintaan uji.
- **Fallback**: pengalihan ke penyedia atau model cadangan ketika yang utama gagal; menaikkan ketersediaan tetapi mengubah mutu, latensi, dan biaya.
- **Badai retry**: lonjakan beban akibat semua klien mengulang panggilan ke penyedia yang sedang sakit; dengan r ulangan dan kegagalan total, beban menjadi r + 1 kali.
- **Token bucket**: algoritma batas laju: ember berkapasitas C diisi r token per detik; tiap permintaan mengambil satu token.
- **Kaskade model**: mencoba model murah dulu dan naik ke model mahal hanya bila jawaban gagal pemeriksaan (contoh riset: FrugalGPT). Pemilihan model per permintaan secara umum (*Routing model*) milik M45.
- **Span**: satu langkah bernama dalam jejak, dengan waktu mulai/selesai, atribut, dan induk.
- **Konvensi semantik GenAI (OpenTelemetry)**: daftar nama span, atribut, metrik, dan event standar untuk operasi AI generatif (`gen_ai.*`), dikelola di repo `semantic-conventions-genai`, status Development (Des 2026).
- **MDE (minimum detectable effect)**: perubahan sejati terkecil yang tertangkap dengan power tertentu, \((z_{1-\alpha/2}+z_{1-\beta})\cdot\mathrm{SE}\).
- **Gerbang tiga hasil**: aturan keputusan LOLOS (batas bawah > −m), GAGAL (batas atas < 0), selain itu RAGU (data tidak cukup).
- **Non-inferioritas**: membuktikan kandidat tidak lebih buruk dari dasar melebihi margin m (batas bawah CI > −m).
- **Kanari**: versi baru yang dilayani ke persentase kecil lalu lintas untuk mendeteksi masalah sebelum rilis penuh.
- **Shadow (pipeline bayangan)**: lalu lintas nyata digandakan ke versi kandidat tanpa ditampilkan ke pengguna.
- **Aturan tiga**: bila 0 kejadian dalam n percobaan, batas atas 95% peluangnya ≈ 3/n.
- **ID model tersemat**: ID yang menunjuk satu versi model yang tidak berubah selama ID itu hidup (lawan dari alias yang bisa berpindah).
- **Masa pemberitahuan pensiun**: jarak minimal antara pengumuman deprecation dan pensiun model (Anthropic ≥ 60 hari untuk model publik; OpenAI ≥ 6 bulan untuk model GA, per Des 2026).

Istilah milik modul lain yang dipakai (tautkan, jangan definisikan ulang): Biaya per tugas dan Routing model (M45), Prompt injection (M32), LLM sebagai juri dan McNemar (M40), TTFT/TPOT (M39), Guardrail (M43), Interval kepercayaan (M40).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau perlu dibaca hati-hati
- **Versi litellm yang tercemar.** Dikoreksi verifikator 24 Des 2026: berkas YAML advisori PYSEC-2026-2 dibaca lengkap, dan `affected.versions` memuat 1.82.7 dan 1.82.8 (sumber primer; PyPI JSON: kedua versi 404, 1.82.6 masih ada). Insiden kedua (1.107.0, Oktober 2026) tetap hanya dari sumber sekunder (StepSecurity, Mend, Security Boulevard lewat pencarian); PyPI tidak memuat rilis final 1.107.0 (hanya 1.107.0rc3/rc4, lalu 1.108.0), konsisten dengan penarikan tetapi bukan bukti. Halaman boleh menulis "dua versi, 1.82.7 dan 1.82.8 (Maret 2026)" + tautan advisori, dan menyebut insiden kedua sebagai "dilaporkan".
- **Helicone pindah tangan kedua kali** (Experiential Labs): hanya satu sumber sekunder (Dealroom) → tidak ditulis di halaman.
- **Tanggal ganti nama Envoy AI Gateway → Agent Router** (±10 Sep 2026): dari AAIF/Tetrate lewat pencarian; yang dicek langsung hanya redirect GitHub API.
- **Papers with Code berhenti 24–25 Jul 2025**: hanya sumber sekunder; tidak ada pengumuman Meta/HF yang dibuka.
- **Humanloop ditutup 8 Sep 2025**: dari ringkasan pencarian yang mengutip changelog Humanloop dan TechCrunch 13 Agu 2025; halaman changelog tidak dibuka langsung.
- **Tanggal pengumuman ClickHouse–Langfuse 16 Jan 2026**: dari pencarian (beberapa sumber); blog Langfuse yang dibuka memastikan akuisisi dan "no planned changes to licensing", tetapi tanggalnya tidak terbaca.
- **Buku *AI Engineering*:** tanggal digital Des 2024 vs cetak ±7 Jan 2025 berbeda antar penjual; halaman O'Reilly tidak terbaca.
- **Video `ZnJGe97Rn5o`** (14 Des 2026): hanya judul dan kanal yang terverifikasi; isinya tidak dicek per menit.
- **promptfoo**: versi npm 0.128.0 berasal dari pramuka S3 dan tidak dicek ulang; paket PyPI `promptfoo` 0.2.0 (2026-09-18) adalah pembungkus Python, bukan rilis utama.
- **Lisensi LiteLLM dan Phoenix**: PyPI menulis MIT dan Elastic-2.0; GitHub melaporkan NOASSERTION untuk keduanya. Berkas LICENSE tidak dibuka; untuk LiteLLM ada direktori enterprise berlisensi lain (umum diketahui, belum dibaca di riset ini).
- **Throughput CPU** diukur dengan Transformer `torch.nn` berbobot acak (smoke 6 langkah). Throughput `llm_mini` sungguhan bisa berbeda (RoPE, SwiGLU, pemuatan data); estimasi capstone A jalur CPU adalah orde besaran.
- **Rubrik, bobot, dan 25 butir daftar periksa** adalah rancangan kursus, bukan standar eksternal (diberi label di §7.4 dan §11.3).
- **`test_eval_gate.py`** bergantung pada `llm_mini/eval.py` (M40) dan `llm_mini/bahasa_mini.py` (Fase 0B) yang per 24 Des 2026 belum ada di `project/` (hanya `rng.py`). Prototipe memakai salinan `bahasa_mini_ref.py` R03.
- Judul halaman NeurIPS Call for Reproducibility masih "NeurIPS 2025 Call For Reproducibility", padahal URL dan isinya 2026 (MLRC 2026, Sydney); dikutip sebagai 2026.
- **Langfuse AI Gateway** (temuan verifikator): situs Langfuse pada 24 Des 2026 menampilkan banner "Langfuse launches AI Gateway" (`langfuse.com/blog/introducing-gateway`). Halamannya belum dibaca, jadi Langfuse tidak dimasukkan ke daftar gateway §2.2. Periksa dulu sebelum halaman menyebut Langfuse hanya sebagai alat observability.
- **Hitungan lowongan** berubah dari jam ke jam dan bergantung cara menghitung (entri vs judul unik). Halaman sebaiknya menulis "±690 dan ±830 judul unik pada 24 Des 2026" dan tidak memakai angka ini sebagai ukuran tim.

### 15.2 Koreksi terhadap spesifikasi, pramuka, dan FACTS
- **Pramuka S3 §6 (alat):** perlu diperbarui. Phoenix kini 23.3.0 (2026-12-23; S3: 23.2.0), LangSmith SDK 0.18.3 (S3: 0.18.2). S3 tidak mencatat: Helicone → Mintlify (maintenance mode), Traceloop → ServiceNow, insiden rantai pasok litellm (PYSEC-2026-2), Envoy AI Gateway → Agent Router, inti Rust LiteLLM, dan rilis v0.1.0 repo konvensi GenAI (2026-11-21).
- **FACTS §2 (metrik OTel GenAI):** benar untuk repo baru. Tambahan: paket Python `opentelemetry-semantic-conventions` 0.67b2 masih memuat konstanta lama (nama metrik `gen_ai.client.operation.duration` dan `gen_ai.client.token.usage`, atribut `gen_ai.usage.cache_creation.input_tokens`) dan menandai semuanya "moved"; kode kursus sebaiknya menulis string atribut dari repo baru.
- **Spesifikasi, "Aset nyata":** lab disebut memakai kalkulator dan data M45, tetapi riset M45 belum final saat riset ini. Harga di §2.5 diambil dari FACTS (sudah dicek R27/R29/R33); builder M46 sebaiknya memakai kalkulator M45 bila sudah ada dan angka harganya sama.
- **Spesifikasi, "peluang gerbang gagal palsu":** angkanya bergantung aturan gerbang (naif 45,5% vs "bukti regresi" 2,6% pada skenario yang sama). Halaman harus selalu menyebut aturannya.
- **Spesifikasi `lab-gerbang-regresi`:** disarankan menambah keluaran ketiga RAGU (gerbang tiga hasil); tanpa itu lab mengajarkan bahwa "tidak terbukti lebih buruk" = "setara", yang keliru (contoh 1-gram vs 3-gram).
- **Tidak ada koreksi terhadap OWNERSHIP.** Istilah Routing model (M45), Prompt injection (M32), Guardrail (M43), LLM sebagai juri dan Interval kepercayaan (M40), TTFT/TPOT (M39) ditautkan, tidak didefinisikan ulang.

### 15.3 Log tindakan pada venv bersama
- 24 Des 2026: `uv pip install opentelemetry-sdk==1.46.2` ke `.work/venv` setelah `--dry-run` menunjukkan hanya menambah `opentelemetry-sdk` 1.46.2 dan `opentelemetry-semantic-conventions` 0.67b2 (tanpa mengubah paket lain). Orchestrator perlu menambahkan keduanya ke `tools/requirements-venv.txt` bila ingin dipin.

### 15.4 Koreksi dari build dan review M46 (26 Des 2026)
- Hemat routing §2.5 ditulis −61,2%; nilai tepatnya 61,25% (1 − 0,008525/0,022 = 0,6125; pembulatan float memberi 61,2 atau 61,3). Halaman menulis 61,25%. `cost.py` M45 kini ada dan dicek silang di `statistik_gerbang.py`: hasil identik ($0,022; $0,008525; $0,005587; $0,0144; $0,018; Batch $0,011).
- Koordinat 3D §7.1 hanya saran; beberapa node digeser karena label bertumpuk. Algoritma sim3d dan keempat vektor uji tidak berubah (285/3/288; 0/285/3, p95 4.235; 867 ditolak dari 1.486; 55 diblok, 9 lolos). Catatan lab sempat menyebut tangkapan guardrail 0,95 "tidak pernah nol" pada seed 46; terukur 0 (64 diblok). Kini: 0,90 → 1 lolos; 0,95 seed 46 → 0; seed 1 → 2.
- `jejak_contoh.py`: atribut buatan aplikasi diberi awalan `app.*`; atribut `gen_ai.data_source.id` dibuang karena tidak terverifikasi di repo semantic-conventions-genai. Semua atribut `gen_ai.*` yang dicetak dan angka keluaran (7 span, 4.530 ms, 92,3%, $0,00998) tetap sama.
- Estimasi capstone B jalur CPU (27,5 menit) diberi rentang ±24–28 menit, karena M39 mengukur TTFT 3,08 detik saat mesin sepi (bukan 4,09). Semua vektor riset lain dihasilkan ulang tanpa selisih (MDE, P(GAGAL) eksak + simulasi seed 46, tiga hasil, n* 1.707,3, kanari, aturan tiga, biaya, estimator, gateway termasuk 27,40 detik half-open naif, model mini 78 soal, 79/418 vs 151/418).
- Builder M46 menemukan bug seri di `project/llm_mini/eval.py` (M40): argmax "indeks pertama menang" plus jawaban benar selalu di indeks 0. `test_eval_gate.py` memakai penilai sendiri (seri = salah) plus `test_seri_harus_dihitung_salah`; orchestrator juga memperbaiki eval.py.
- Klaim yang tetap berlabel sekunder atau belum terverifikasi: insiden litellm kedua (Okt 2026), Papers with Code berhenti Juli 2025, tanggal penutupan Humanloop, Agent Router pindah ke AAIF (±Sep 2026), tanggal edisi buku AI Engineering. Banner "Langfuse launches AI Gateway" (§15) belum dibaca; Langfuse hanya ditulis sebagai alat observability.
- Review (162 fakta, 1 salah): waktu capstone A jalur CPU "8.538 detik" menjadi "≈ 8.537 detik" (6 × 1.874.688 × 4·10⁷ = 4,4992512·10¹⁴ FLOP / 52,7·10⁹ = 8.537,48 detik; jam tetap 2,37), juga di penjelasan kuis 14. Perapian lain: SE didefinisikan saat pertama muncul, H1 dan σ₀/σ₁ penurunan kanari dijelaskan, callout intuisi kedua untuk aturan tiga (0,99³⁰⁰ ≈ 4,9% dan 0,995³⁰⁰ ≈ 22%).

### Log verifikasi (24 December 2026)

Agent verifikasi independen. Lint awal `ok: true` tanpa error. Cakupan spesifikasi lengkap: 5 lab dengan algoritma dan ≥ 3 vektor uji, G1–G6, 11 istilah, 8 deliverable, 3 hitungan wajib, 4 miskonsepsi, 2 berkas `project/`; `meta.fns` kosong. Hitungan ulang ditulis dari nol di `.work/scratch/verifikasi-M46/cek.py`, bukan dengan menjalankan skrip riset.

| # | Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Postmortem Anthropic: bug routing sejak 5 Agu 2025 (±0,8% permintaan Sonnet 4), load balancing 29 Agu, ±30% pengguna Claude Code terdampak | benar | anthropic.com/engineering/a-postmortem-of-three-recent-issues | — |
| 2 | Postmortem: miskonfigurasi TPU 25 Agu, approximate top-k XLA:TPU, "relied too heavily on noisy evaluations", kanari, perbaikan routing tuntas 16–18 Sep | benar | idem | — |
| 3 | Insiden OpenAI 11 Des 2024: deploy 15.12 PST, gangguan 15.16–19.38 PST, lolos uji staging, cache DNS menunda ±20 menit | benar | status.openai.com/incidents/ctrsv3lwd797/write-up | — |
| 4 | Sycophancy GPT-4o: rilis Kamis 24 sampai Jumat 25 Apr 2025, tambalan system prompt Minggu, rollback penuh Senin 28 Apr ±24 jam, eval luring "looked good", A/B kecil, fase alpha opt-in | benar | openai.com/index/expanding-on-sycophancy | — |
| 5 | Anthropic memberi pemberitahuan ≥ 60 hari untuk model publik | benar | platform.claude.com/docs/en/about-claude/model-deprecations | — |
| 6 | `claude-opus-4-5-20251101`: deprecated 23 Nov 2026, pensiun 22 Jan 2027; `claude-sonnet-4-5-20250929`: 30 Sep 2026 → 30 Nov 2026 | benar | idem (tabel) | — |
| 7 | ID model Anthropic tersemat, format tanpa tanggal sejak generasi 4.6, alias lama dikecualikan | benar | …/models/model-ids-and-versions | — |
| 8 | OpenAI: GA ≥ 6 bulan, varian khusus dan model gambar ≥ 3 bulan, preview ±2 minggu; cek `shutdown_date` di CI; "A model_not_found error alone doesn't confirm retirement"; grader dibandingkan dengan label manusia | benar | developers.openai.com/api/docs/deprecations | — |
| 9 | `tts-1` dimatikan 6 Jan 2027, pemberitahuan 1 Okt 2026 | benar | idem | — |
| 10 | NeurIPS 2026 × MLRC 2026 lewat TMLR; jendela 20 Jun 2025 – 30 Sep 2026; "positive confirmations … failures to reproduce" | benar | neurips.cc/Conferences/2026/CallForReproducibility | — |
| 11 | Repo `semantic-conventions-genai` dibuat 2026-05-05, rilis v0.1.0 2026-11-21, Apache-2.0 | benar | GitHub API | — |
| 12 | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` = NO_CONTENT (default) / SPAN_ONLY / EVENT_ONLY / SPAN_AND_EVENT; atribut `…_ref` | benar | docs/README.md repo konvensi | — |
| 13 | Daftar metrik `gen_ai.client.inference.*` | benar, tetapi tidak lengkap | docs/gen-ai/client-inference.md | §2.4: ditambah `operation.input_tokens`/`operation.output_tokens` |
| 14 | Versi, tanggal, lisensi PyPI 15 paket (litellm 1.115.0, langfuse 5.3.0, arize-phoenix 23.3.0 Elastic-2.0, traceloop-sdk 0.64.2, openinference 0.1.48, mlflow 3.19.0, opik 2.5.16, langsmith 0.18.3, weave 0.54.1, logfire 6.3.0, inspect-ai 0.3.298, deepeval 4.3.7, opentelemetry-util-genai 1.4b0, opentelemetry-sdk 1.46.2, semconv 0.67b2) | benar | PyPI JSON per paket | — |
| 15 | Paket PyPI `opentelemetry-semantic-conventions-genai` belum ada | benar (404) | PyPI | — |
| 16 | PYSEC-2026-2: dua versi litellm bermalware setelah token terekspos lewat dependensi Trivy; diubah 2026-03-24 | benar | github.com/pypa/advisory-database (YAML) | — |
| 17 | "Versi 1.82.7 dan 1.82.8 hanya dari laporan vendor keamanan" | salah sumber: kedua versi tercantum di advisori primer | YAML `affected.versions`; PyPI 404 untuk keduanya | §2.2, §6, §15.1 diperbarui |
| 18 | Insiden litellm kedua (1.107.0, Okt 2026) | tidak bisa diverifikasi primer | PyPI: tidak ada rilis final 1.107.0 (rc3/rc4, lalu 1.108.0) | tetap "dilaporkan"; observasi PyPI ditambah di §15.1 |
| 19 | Envoy AI Gateway → `theagentrouter/agent-router` (Apache-2.0); Portkey MIT; litellm di GitHub NOASSERTION + "Rust core with Python SDK" | benar | GitHub API | — |
| 20 | Promptfoo → OpenAI 9 Mar 2026; Helicone → Mintlify 3 Mar 2026, maintenance mode; Traceloop → ServiceNow Mar 2026 | benar | openai.com, mintlify.com/blog, traceloop.com/blog | — |
| 21 | ClickHouse–Langfuse 16 Jan 2026 | tanggal tidak terverifikasi (blog tidak menampilkan tanggal) | langfuse.com/blog/joining-clickhouse | sudah di §15.1; banner "Langfuse launches AI Gateway" dicatat |
| 22 | "Anthropic 694, OpenAI 832 lowongan" | salah label: itu jumlah judul unik; entri lowongan 736 dan 885 | API Greenhouse dan Ashby, dicek ulang hari yang sama | §0, §2.8, §5.1, §15.1, Fakta lintas modul, sidecar `lowongan` |
| 23 | "Judul 'Applied AI' terbanyak di keduanya" | salah untuk Anthropic bila semua kata kunci sidecar dihitung ("Security" 56 > 51) | sidecar `lowongan` | Fakta lintas modul diperjelas |
| 24 | arXiv 2307.09009: GPT-4 Maret 2023 84% → Juni 2023 51% | benar | abstrak arXiv | — |
| 25 | arXiv 2305.05176 FrugalGPT "up to 98%" atau +4%; 2406.18665 RouteLLM "over 2 times in certain cases" | benar | abstrak arXiv | — |
| 26 | arXiv 2209.09125: wawancara 18 MLE | benar | abstrak arXiv | — |
| 27 | Yan dkk. terbit 8 Jun 2024; Schulman 24 Jan 2020 | benar | applied-llms.org; joschu.net | — |
| 28 | 10 ID video (8 di tabel + 2 cadangan): judul, kanal, durasi, tanggal terbit, embed (CS336 tidak bisa di-embed) | benar | tools/yt-verify.mjs | — |
| 29 | Harga Opus 5.6 $4/$20, Sonnet 5.6 $2/$10, Haiku 5.5 $0,10/$0,50, baca cache 0,05× dan 0,1×, Batch −50%, H100 $4,29–4,79/jam, puncak 989/312 TFLOPS, nanochat 3,04 → 1,65 jam | konsisten dengan FACTS | _swarm/FACTS.md, _swarm/FACTS-RISET.md | — |
| 30 | P(GAGAL) eksak 4 aturan (7 skenario), tiga hasil (6 skenario), simulasi seed 46 (5 skenario + run1), n* = 1.707,3, ukuran kanari (5 × 4), 11 vektor keputusan | benar, identik | cek.py (dihitung ulang) | — |
| 31 | Biaya ($0,022 / $0,008525 / $0,0144 / $0,005587 / $0,018), compute capstone (2,37 / 1,31 / 4,15 / 4,94 jam), SAE 4,755·10¹⁶ FLOP ≈ 8,5 menit, retry, aturan tiga | benar | cek.py | — |
| 32 | Vektor uji `lab-arsitektur-produksi-3d` (empat skenario) | benar: implementasi ulang dari pseudo-code §7.1 memberi angka identik | cek.py | — |
| 33 | Vektor 5 `lab-pohon-keputusan` vs pseudo-code | tidak konsisten: string "(latensi ketat)" hanya ada di vektor dan sidecar | sidecar | pseudo-code §7.3 diselaraskan |
| 34 | Signature OTel SDK 1.46.2 (TracerProvider, get_tracer, start_span, start_as_current_span, InMemorySpanExporter, set_span_in_context) | benar; parameter privat tidak ditulis | `inspect.signature` | catatan di §4.4 |
| 35 | CS336 sebagai sumber pembanding (spesifikasi) | celah kecil: belum ada URL kursus | cs336.stanford.edu (judul halaman) | URL ditambah di §13 |

### Fakta lintas modul
- Anthropic: sejak generasi Claude 4.6 ID model tanpa tanggal (`claude-{name}-{major}[-{minor}]`) dan tiap ID menunjuk versi tersemat yang tidak berubah selama ID hidup; jaminan tidak berlaku untuk alias kemudahan model lama — platform.claude.com/docs/en/about-claude/models/model-ids-and-versions, 2026-12-24
- Anthropic: pemberitahuan minimal 60 hari sebelum pensiun model publik; status Active/Legacy/Deprecated/Retired; `claude-opus-4-5-20251101` deprecated 2026-11-23 → pensiun 2027-01-22; `claude-sonnet-4-5-20250929` pensiun 2026-11-30 — platform.claude.com/docs/en/about-claude/model-deprecations, 2026-12-24
- OpenAI: masa pemberitahuan pensiun minimal 6 bulan (GA), 3 bulan (varian khusus dan model gambar), model preview bisa ±2 minggu; anjuran memeriksa `shutdown_date` di CI; `tts-1` mati 2027-01-06 — developers.openai.com/api/docs/deprecations, 2026-12-24
- Google Gemini: tanggal pensiun yang tercantum adalah tanggal paling awal; tanggal pasti dikomunikasikan "with advance notice" tanpa angka masa pemberitahuan — aistudio.google.com/docs/deprecations, 2026-12-24
- OTel GenAI: repo `semantic-conventions-genai` dibuat 2026-05-05, rilis v0.1.0 2026-11-21, status Development; span inferensi `{gen_ai.operation.name} {gen_ai.request.model}` kind CLIENT dengan Required `gen_ai.operation.name` + `gen_ai.provider.name`; span tool `execute_tool {gen_ai.tool.name}` INTERNAL — github.com/open-telemetry/semantic-conventions-genai, 2026-12-24
- OTel GenAI: konten pesan default tidak dicatat; variabel `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` bernilai NO_CONTENT (default) / SPAN_ONLY / EVENT_ONLY / SPAN_AND_EVENT — docs/README.md repo konvensi, 2026-12-24
- Paket Python `opentelemetry-semantic-conventions` 0.67b2 menandai semua konstanta GEN_AI_* "moved" dan masih memakai nama metrik lama serta `cache_creation` (repo baru: `cache_write`); `opentelemetry-sdk` 1.46.2 + semconv 0.67b2 kini terpasang di venv proyek — introspeksi [mesin], 2026-12-24
- Postmortem Anthropic (17 Sep 2025): tiga bug infrastruktur Agu–Sep 2025 (routing ke server konteks 1M sejak 5 Agu, ±0,8% permintaan Sonnet 4; korupsi keluaran TPU sejak 25 Agu; miskompilasi approximate top-k XLA:TPU); ±30% pengguna Claude Code terdampak setidaknya sekali; eval berderau dan kontrol privasi memperlambat deteksi — anthropic.com/engineering/a-postmortem-of-three-recent-issues, 2026-12-24
- OpenAI 11 Des 2024: layanan telemetri baru membebani control plane Kubernetes sehingga DNS gagal; semua layanan terganggu 15.16–19.38 PST; sudah diuji di staging — status.openai.com/incidents/ctrsv3lwd797/write-up, 2026-12-24
- Rollback GPT-4o: rilis 24–25 Apr 2025, rollback penuh mulai 28 Apr 2025 dan memakan ±24 jam; eval luring dan uji A/B "looked good" — openai.com/index/expanding-on-sycophancy, 2026-12-24
- Kepemilikan alat LLMOps: Langfuse → ClickHouse (Jan 2026, lisensi tidak berubah); Helicone → Mintlify (3 Mar 2026, maintenance mode); Traceloop → ServiceNow (Mar 2026, OpenLLMetry tetap open source); Promptfoo → OpenAI (diumumkan 9 Mar 2026, proyek open source dilanjutkan) — pengumuman primer, 2026-12-24
- litellm: advisori PYSEC-2026-2 (diubah 2026-03-24) dua versi PyPI memuat malware pencuri kredensial setelah token API terekspos lewat dependensi Trivy; versi terbaru 1.115.0 (2026-12-22, PyPI MIT); deskripsi repo "Rust core with Python SDK" — PyPA advisory database + PyPI JSON + GitHub API, 2026-12-24
- Envoy AI Gateway kini bernama Agent Router (repo `theagentrouter/agent-router`, Apache-2.0, Agentic AI Foundation) — GitHub API (redirect), 2026-12-24
- Arize Phoenix 23.3.0 (2026-12-23) berlisensi Elastic-2.0, source-available bukan OSI; Langfuse SDK 5.3.0 MIT; traceloop-sdk 0.64.2 Apache-2.0; MLflow 3.19.0 Apache-2.0 — PyPI JSON, 2026-12-24
- Papan lowongan publik 24 Des 2026: Anthropic 736 entri lowongan (694 judul unik, Greenhouse), OpenAI 885 entri (832 judul unik, Ashby); di antara kata kunci peran di §2.8, "Applied AI" terbanyak di keduanya (kata kunci non-peran "Security" lebih banyak di Anthropic: 56 judul) — API papan lowongan, 2026-12-24
- NeurIPS 2026 bermitra dengan MLRC 2026: makalah reproduksi wajib diterima TMLR dalam jendela 20 Jun 2025 – 30 Sep 2026, dan konfirmasi positif, replikasi parsial, serta kegagalan mereproduksi diterima — neurips.cc/Conferences/2026/CallForReproducibility, 2026-12-24
- Mesin kursus (torch 2.16.0+cpu, 4 thread, fp32): matmul 1024³ 275,8 GFLOP/s; Transformer acak 1,87 juta parameter 4.686 token/dtk forward+backward (52,7 GFLOP/s efektif) — [smoke] [mesin], 2026-12-24
- Gerbang regresi berpasangan (n 200, akurasi 0,80, laju diskordan 0,10, kualitas setara): gagal palsu gerbang naif 45,52%, gerbang "bukti regresi" 2,60% tetapi meloloskan regresi 3 poin 72,6%; RAGU hilang di atas n* = 4z²d/m² ≈ 1.707 (m 0,03) — [dijalankan] enumerasi eksak, 2026-12-24
