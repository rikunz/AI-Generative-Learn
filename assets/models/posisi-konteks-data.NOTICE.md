# posisi-konteks-data — NOTICE

**Isi.** Akurasi model bahasa terhadap posisi informasi relevan di konteks, disalin dari tabel dua paper. Dipakai
`lab-posisi-konteks-3d` dan Gambar 27.3 di `modules/m27-prompting-konteks/`. Tidak ada angka buatan atau hasil interpolasi
di berkas aset; interpolasi permukaan dilakukan di browser (labs.js) dan diberi label.

| Bagian | Sumber | Isi yang disalin |
|---|---|---|
| `liu2023` | Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang. *Lost in the Middle: How Language Models Use Long Contexts.* arXiv 2307.03172v3 (diterima TACL). https://arxiv.org/abs/2307.03172 ; https://arxiv.org/html/2307.03172v3 | Lampiran G Tabel 5–7 (akurasi QA multi-dokumen NaturalQuestions-Open per posisi dokumen jawaban, 10/20/30 dokumen) untuk GPT-3.5-Turbo (16K), Claude-1.3 (100K), LongChat-13B (16K), MPT-30B-Instruct; GPT-3.5-Turbo (4K) 20 dokumen; Tabel 1 (closed-book, oracle); Tabel 3 (rata-rata token input) |
| `zhang2026` | Zhang, Cui, Huang, Sang. *Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks.* arXiv 2605.23170v1 (Mei 2026). https://arxiv.org/abs/2605.23170 ; https://arxiv.org/html/2605.23170v1 | Tabel 1 (filler `with_solutions`: akurasi akhir dan selisih tengah − akhir, 9 model, 8K/32K/64K, N = 50 per sel, seed 42; sel yang lolos uji Fisher berkoreksi Bonferroni) dan Tabel 16 (filler `questions_only_v2`: akurasi akhir dan tengah, 4 model) |

**Lisensi.** Angka hasil eksperimen yang dikutip dari paper (fakta, bukan ekspresi kreatif) dengan atribusi penuh di atas.
Tidak ada teks, gambar, atau tabel paper yang disalin utuh; gambar di halaman digambar ulang ("diadaptasi dari").

**Tanggal.** Angka dibaca dan diverifikasi agent riset dan verifikator independen M27 pada 24 Des 2026 (riset R27 §5.4,
§7.2, log verifikasi butir 23 dan 28). Aset dibuat 25 Des 2026.

**Cara membuat.** `python modules/m27-prompting-konteks/code/buat_aset.py` (Python 3.12, tanpa dependensi) membaca
`research/data/R27-prompting-konteks.json` bagian `posisi_konteks` dan menulis `assets/models/posisi-konteks-data.js`
(± 3 kB). Perubahan terhadap sidecar: hanya pengemasan ulang (kunci `kutipan` ditambahkan); nilai tidak diubah.

**Batas.** Model 2023 (GPT-3.5-Turbo, Claude-1.3, LongChat-13B, MPT-30B-Instruct) sudah usang; angkanya bukti historis pola.
Tugas kedua paper berbeda (QA dokumen vs GSM8K yang ditanam di filler), jadi akurasinya tidak boleh dibandingkan langsung.
