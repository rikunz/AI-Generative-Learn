# M19 — Mixture of Experts

```json
{
  "code": "M19",
  "slug": "mixture-of-experts",
  "title": "Mixture of Experts",
  "short": "Mixture of Experts",
  "part": "p4",
  "level": "Lanjut",
  "minutes": 180,
  "prereq": ["M12", "M16"],
  "wave": 3,
  "scope": "MoE dari gagasan 1991 sampai model terbuka triliunan parameter: router dan top-k, load balancing dengan dan tanpa auxiliary loss, shared expert, MoE sangat jarang, hitungan parameter total vs aktif, serta dampaknya pada training dan serving.",
  "anchors": ["s-gagasan", "s-router", "s-load-balancing", "s-shared-expert", "s-sangat-jarang", "s-total-vs-aktif", "s-training-moe", "s-serving-moe", "s-spesialisasi"],
  "labs": [
    { "id": "lab-router-3d", "title": "Token Mengalir ke Expert", "kind": ["3D", "aset nyata"] },
    { "id": "lab-load-balancing", "title": "Keseimbangan Beban & Expert Collapse", "kind": ["2D", "training live"] },
    { "id": "lab-kalkulator-moe", "title": "Kalkulator Total vs Aktif", "kind": ["2D", "kalkulator"] },
    { "id": "lab-tren-sparsity", "title": "Makin Jarang dari Tahun ke Tahun", "kind": ["2D", "aset nyata"] },
    { "id": "lab-spesialisasi", "title": "Apakah Expert Benar-benar Spesialis?", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Mixture of Experts", "Expert", "Router", "Top-k routing", "Load balancing loss", "Loss-free balancing", "Shared expert", "Routed expert", "Expert collapse", "MoE sangat jarang", "LatentMoE", "Conditional computation"],
  "fns": ["torch.Tensor.gather", "torch.sigmoid", "numpy.argsort", "transformers.models.mixtral.modeling_mixtral.load_balancing_loss_func", "torch.where", "torch.Tensor.index_add_", "torch.zeros_like", "torch.Tensor.chunk", "torch.nn.Module.register_buffer"],
  "assets": ["nanowhale-artefak", "konfig-model", "tabel-moe"],
  "project": ["project/llm_mini/moe.py"],
  "videos": ["v-router-moe"]
}
```

**Pertanyaan pemandu.** Bagaimana model bisa punya dua triliun parameter tetapi hanya memakai beberapa persen di antaranya untuk setiap token?

Pemilik kursus menyebut MoE secara khusus. Pada 2026 MoE adalah bentuk standar model terbuka besar, jadi modul ini dibuat setara rincinya dengan modul attention.

## Tujuan belajar
1. Menjelaskan gagasan MoE: banyak sub-jaringan, sebuah router memilih beberapa per token, FFN blok diganti layer MoE.
2. Menghitung keluaran layer MoE: skor router, top-k, normalisasi bobot, jumlah berbobot keluaran expert.
3. Menjelaskan expert collapse dan dua keluarga obatnya: auxiliary loss dan penyeimbangan lewat bias dinamis tanpa loss tambahan.
4. Menjelaskan shared expert, expert berukuran kecil dalam jumlah banyak, dan pergeseran skor router dari softmax ke sigmoid.
5. Menghitung parameter total dan aktif dari konfigurasi, serta membaca notasi nama seperti `…T-A…B`.
6. Menjelaskan dampak pada training (keseimbangan, komunikasi antar-GPU, expert parallelism) dan serving (memori mengikuti total, komputasi mengikuti aktif, kuantisasi per jenis modul).
7. Menilai klaim "expert adalah spesialis" dengan data routing nyata.

## Outline
1. `s-gagasan` Dari Jacobs dkk. (1991) ke sparse gating (2017), Switch Transformer, lalu MoE open-weight populer pertama.
2. `s-router` Router linear, skor, top-k, normalisasi; di mana layer MoE berada di dalam blok.
3. `s-load-balancing` Expert collapse; auxiliary loss; kapasitas; penyeimbangan tanpa loss tambahan.
4. `s-shared-expert` Expert kecil-kecil dan shared expert; alasan desainnya.
5. `s-sangat-jarang` Tren 2024–2026: ratusan expert per layer, belasan aktif; MoE di dimensi laten.
6. `s-total-vs-aktif` Hitungan parameter total, aktif, dan porsi aktif; membaca nama dan kartu model.
7. `s-training-moe` Training MoE: stabilitas, komunikasi, routing terbatas per grup.
8. `s-serving-moe` Serving MoE: memori vs komputasi, kuantisasi per modul, throughput.
9. `s-spesialisasi` Apa yang sebenarnya dipelajari expert; bukti dan keraguan.

## Penurunan & hitungan wajib
- Satu token melewati layer MoE 4 expert top-2 dengan angka: skor, pemilihan, bobot, keluaran.
- Parameter layer MoE: \(E \times\) parameter expert + router \(d \times E\); parameter aktif per token.
- Load balancing loss gaya Switch: hasil kali porsi token dan porsi probabilitas router per expert, dijumlahkan dan diskalakan E.
- Porsi expert aktif dan porsi parameter aktif untuk minimal delapan model dari konfigurasi resmi.

## Lab interaktif wajib
- **`lab-router-3d` Token Mengalir ke Expert** (3D, aset nyata). Token sebuah kalimat mengalir dari router ke expert terpilih di ruang 3D; ketebalan aliran = bobot. Sumber data: keputusan routing sungguhan dari `nanowhale-100m` (aset `nanowhale-artefak`, inferensi CPU dengan forward tulis-ulang R19), dengan mode model mini acak sebagai pembanding. Karena nanowhale hanya punya 4 expert top-2 (50% aktif), lab dipasangkan dengan panel skala nyata dari `konfig-model` (mis. ratusan expert, beberapa persen aktif); MoE publik yang lebih realistis (Granite-3.1-1B-A400M 2,67 GB, OLMoE 6,9B) melebihi anggaran unduhan. Klik expert untuk daftar token yang ia terima. *Yang harus disadari:* tiap token hanya membangunkan sebagian kecil jaringan, dan token berbeda membangunkan bagian berbeda.
- **`lab-load-balancing` Keseimbangan Beban & Expert Collapse** (2D, training live). Router mainan dilatih di browser pada data sintetis: tanpa penyeimbang beberapa expert mati; dengan auxiliary loss atau bias dinamis beban merata. Pilihan skor softmax atau sigmoid. Histogram beban per expert bergerak selama training. *Yang harus disadari:* tanpa mekanisme penyeimbang, MoE runtuh menjadi beberapa expert saja.
- **`lab-kalkulator-moe` Kalkulator Total vs Aktif** (2D, kalkulator). Isi jumlah expert, top-k, shared expert, dimensi; atau pilih preset model nyata. Keluaran: parameter total, aktif, porsi aktif, memori per dtype, dan perbandingan dengan model dense seukuran parameter aktifnya.
- **`lab-tren-sparsity` Makin Jarang dari Tahun ke Tahun** (2D, aset nyata). Porsi expert aktif dan porsi parameter aktif terhadap tanggal rilis, dihitung dari konfigurasi resmi. *Yang harus disadari:* porsi aktif turun dari seperempat menjadi beberapa persen dalam tiga tahun.
- **`lab-spesialisasi` Apakah Expert Benar-benar Spesialis?** (2D, aset nyata). Matriks jenis token (kata benda, angka, tanda baca, kode, bahasa berbeda) × expert dari data routing nyata. Hasilnya ditulis jujur, termasuk bila spesialisasinya lemah.

## Gambar & diagram wajib
- G1 Blok Transformer dengan FFN diganti layer MoE.
- G2 Router: skor → top-k → bobot → jumlah.
- G3 Expert collapse dan dua obatnya.
- G4 Shared expert + routed expert.
- G5 Memori mengikuti total, komputasi mengikuti aktif.
- G6 Garis waktu MoE 1991–2026.
- Video kandidat `v-router-moe`: satu kalimat melewati router MoE (90 detik).

## Kode & fungsi wajib
- Kartu `kind: 'config'` untuk field konfigurasi MoE yang umum (jumlah expert, expert per token, koefisien auxiliary loss, jumlah shared expert), dengan nama persis dari konfigurasi resmi yang dibaca saat riset.
- Proyek benang merah (pemilik): `project/llm_mini/moe.py` (layer MoE: router top-k, shared expert, auxiliary loss, statistik beban; smoke test).
- Kode pendamping: `code/moe_dari_nol.py` (contoh angka modul; dijalankan), `code/hitung_aktif.py` (total dan aktif dari konfigurasi; dicocokkan dengan angka resmi; dijalankan), `code/ekstrak_routing.py` (inferensi CPU model MoE publik kecil → sidecar), `code/moe_mini_introspeksi.py` (model MoE mini acak dari konfigurasi; nama kelas router dan expert; `[introspeksi]`).

## Aset nyata & tool eksternal
- `tabel-moe`: tabel per model (expert, aktif, shared, router, total, aktif) bersumber; untuk model yang tidak mempublikasikan jenis skor router atau metode penyeimbangnya (mis. GLM-4.5, Mistral Large 4, Llama 4, Nemotron, Step-5) tabel menulis "tidak dipublikasikan" atau "belum dicek", bukan tebakan. `nanowhale-artefak`: keputusan routing per token dari MoE gaya DeepSeek-V4 (sqrtsoftplus, noaux_tc, 1 shared expert; `num_hash_layers` 0 dan bias router tidak pernah dilatih), bukan model MoE + MLA. `konfig-model`: preset.
- Istilah "LatentMoE" berasal dari Elango dkk. (arXiv 2601.18089), bukan dari Moonshot; Kimi K3 menamai variannya "Stable LatentMoE" dan memperkenalkan Quantile Balancing, keluarga penyeimbang ketiga di samping auxiliary loss dan pembaruan bias sign-step (R19).

## Deliverable riset
1. **Tabel MoE per model** (sidecar JSON, ≥ 14 model dari 2023 sampai tanggal riset): expert per layer, aktif per token, shared, jenis skor router, metode penyeimbang, parameter total dan aktif, sumber tiap nilai (konfigurasi, kartu model, atau paper). Titik awal: pramuka S2 §2B; setiap nilai dibuka ulang.
2. Rumus persis router, auxiliary loss (Switch, ST-MoE), dan penyeimbangan tanpa loss tambahan dari paper asli; vektor uji.
3. Hitungan total dan aktif yang cocok dengan angka resmi untuk minimal tiga model (S2 §3C sebagai petunjuk).
4. Model MoE publik kecil untuk data routing: ID repositori, lisensi, ukuran, resep ekstraksi, kalimat uji (Indonesia dan Inggris, campur kode dan angka), ukuran artefak.
5. Konfigurasi `lab-load-balancing` yang memperlihatkan collapse dan pemulihannya dalam ≤ 20 detik di browser.
6. Trade-off training dan serving dengan sumber (S2 §2C), termasuk kuantisasi per jenis modul.
7. Bukti tentang spesialisasi expert dari literatur, dan hasil pengukuran sendiri pada data routing.
8. Kelas dan nama field MoE di `transformers` terpasang, dari introspeksi (S3 §8.3 sebagai petunjuk).

## Paper & sumber kunci
- Jacobs, Jordan, Nowlan & Hinton (1991); Jordan & Jacobs (1994).
- Shazeer dkk. (2017), sparsely-gated MoE; Lepikhin dkk. (2020) GShard; Fedus, Zoph & Shazeer (2021) Switch Transformer; Zoph dkk. (2022) ST-MoE.
- Jiang dkk. (2024) Mixtral; Dai dkk. (2024) DeepSeekMoE; Wang dkk. (2024) penyeimbangan tanpa auxiliary loss; DeepSeek-AI (2024) DeepSeek-V3.
- Laporan teknis dan kartu model MoE 2025–2026 (daftar di pramuka S2 §2).
- Video kandidat (S4 §5b): *A Visual Guide to Mixture of Experts* (Grootendorst), *Mistral / Mixtral Explained* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "Tiap expert menangani satu topik, seperti dokter spesialis."
- "Model 1 triliun parameter butuh komputasi 1 triliun parameter per token."
- "MoE menghemat memori." Memori justru mengikuti parameter total.
- "MoE sama dengan ensemble beberapa model."

## Batas cakupan
- FFN biasa: M12. Expert parallelism sebagai skema distribusi: M16. Membaca konfigurasi model utuh: M20. Kuantisasi: M38. Serving: M39.
