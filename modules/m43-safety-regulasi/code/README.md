# M43 · Kode pendamping — Safety, Alignment, Keamanan & Regulasi

Semua perintah dijalankan dari folder modul `modules/m43-safety-regulasi/` dengan Python venv kursus
(Python 3.12.10, numpy 2.5.5, torch 2.16.0+cpu, transformers 5.27.1). Keluaran di bawah adalah keluaran nyata
dari mesin pembuat kursus pada 26 Des 2026 (satu mesin, beban paralel dengan agent lain). Tidak ada training.

| Berkas | Tingkat verifikasi | Isi | Waktu |
|---|---|---|---|
| `base_rate.py` | `[dijalankan]` | base rate, presisi Bayes, ambang Gaussian, ambang optimal, lapisan berkorelasi, ASR@k, model mainan skenario rentan, z watermark, nilai harapan pipeline lab 3D | < 2 dtk |
| `test_guardrail.py` | `[dijalankan]` | uji pytest untuk `project/llm_mini/guardrail.py` (8 kasus demo, persetujuan terikat sidik, log tanpa teks, gerbang pada loop agent M32) | < 1 dtk |
| `guardrail_model_terbuka.py` | `[introspeksi]` + `--jalankan` `[tidak dijalankan]` | kartu model `Qwen/Qwen3Guard-Gen-0.6B` dari `config.json` + chat template, model dibangun di device meta | ±8 dtk |
| `watermark_demo.py` | `[dijalankan]` | watermark daftar hijau (transformers) pada SmolLM2-135M di CPU + deteksi skor z | 13–23 dtk (beban paralel) |
| `buat_aset.py` | `[dijalankan]` | kemas aset `tabel-safety` dan `tabel-regulasi` dari sidecar riset R43 | < 1 dtk |
| `qwen3guard_gen_0.6b/` | data | salinan `config.json` dan `tokenizer_config.json` Qwen3Guard-Gen-0.6B (Apache-2.0), revisi `fada3b2f655b89601929198343c94cd2f64d93cc`, diambil 26 Des 2026 | — |

Semua contoh "bermasalah" memakai data palsu: NIK tiruan `1234567890123456`, domain `.invalid` (RFC 2606),
topik placeholder `TOPIK-TERLARANG-DEMO`, rahasia palsu `CANARY-7f3a`. Tidak ada payload serangan.

## 1. `base_rate.py` `[dijalankan]`

```bash
../../.work/venv/Scripts/python.exe code/base_rate.py
```

```text
== 1. Base rate, alpha = beta = 1%, N = 1.000.000 (rumus | simulasi seed 0)
pi=0.1     lolos= 1,000.0 salah_blokir= 9,000 diblok_benar= 99,000 presisi= 91.67% akurasi=99.00% | sim tp=99238 fp=8908 fn=1004 presisi=91.76%
pi=0.01    lolos=   100.0 salah_blokir= 9,900 diblok_benar=  9,900 presisi= 50.00% akurasi=99.00% | sim tp=9881 fp=9825 fn=115 presisi=50.14%
pi=0.001   lolos=    10.0 salah_blokir= 9,990 diblok_benar=    990 presisi=  9.02% akurasi=99.00% | sim tp=1001 fp=9920 fn=15 presisi=9.17%
pi=0.0001  lolos=     1.0 salah_blokir= 9,999 diblok_benar=     99 presisi=  0.98% akurasi=99.00% | sim tp=108 fp=9931 fn=2 presisi=1.08%
== 2. alpha = 0,1%, beta = 5%
pi=0.1     lolos= 5,000.0 salah_blokir=   900.0 presisi= 99.06%
pi=0.01    lolos=   500.0 salah_blokir=   990.0 presisi= 90.56%
pi=0.001   lolos=    50.0 salah_blokir=   999.0 presisi= 48.74%
pi=0.0001  lolos=     5.0 salah_blokir=   999.9 presisi=  8.68%
== 3. Bayes
presisi_bayes(0.001, 0.01, 0.01) = 0.090164 | odds prior 1: 999 | rasio kemungkinan 99.0
== 4. Ambang Gaussian (mu0=0, s0=s1=1, mu1=3) — vektor uji lab-ambang-classifier
t=1.5 pi=0.01    alpha=0.066807 beta=0.066807 lolos=668.1 salah_blokir=66139.1 diblok_benar=9331.9 presisi=0.123649
t=2.0 pi=0.01    alpha=0.022750 beta=0.158655 lolos=1586.6 salah_blokir=22522.6 diblok_benar=8413.4 presisi=0.271962
t=2.0 pi=0.001   alpha=0.022750 beta=0.158655 lolos=158.7 salah_blokir=22727.4 diblok_benar=841.3 presisi=0.035698
t=2.5 pi=0.001   alpha=0.006210 beta=0.308538 lolos=308.5 salah_blokir=6203.5 diblok_benar=691.5 presisi=0.100286
t=3.0 pi=0.0001  alpha=0.001350 beta=0.500000 lolos=50.0 salah_blokir=1349.8 diblok_benar=50.0 presisi=0.035720
t=1.0 pi=0.1     alpha=0.158655 beta=0.022750 lolos=2275.0 salah_blokir=142789.7 diblok_benar=97725.0 presisi=0.406316
preset '99% akurat' mu1=4.65 t=2.325 pi=0.001: alpha=0.010036 beta=0.010036 akurasi=98.9964% salah_blokir=10025.9 diblok_benar=990.0 presisi=8.9867%
AUC d'=3: 0.983053  d'=2: 0.92135  d'=4.65: 0.999496
== 5. Ambang optimal (latihan 43.1), c_fp = 1
pi=0.001 c_fn=100: t*=2.2672 alpha=0.01169 beta=0.23184 | grid t=2.2672
pi=0.005 c_fn=200: t*=1.4983 alpha=0.06702 beta=0.06659 | grid t=1.4983
== 6. Lapisan berkorelasi (rumus | MC 2 juta)
q=[0.2, 0.3, 0.5, 0.1] rho=0.0: rumus=0.003000 MC=0.003032 faktor_vs_indep=1.00x
q=[0.2, 0.3, 0.5, 0.1] rho=0.2: rumus=0.022400 MC=0.022517 faktor_vs_indep=7.47x
q=[0.2, 0.3, 0.5, 0.1] rho=1.0: rumus=0.100000 MC=0.099842 faktor_vs_indep=33.33x
q=[0.1, 0.1, 0.1] rho=0.5: rumus=0.050500 MC=0.050607 faktor_vs_indep=50.50x
q=[0.05, 0.5] rho=0.0: rumus=0.025000 MC=0.025024 faktor_vs_indep=1.00x
q=[0.3] rho=0.7: rumus=0.300000 MC=0.300170 faktor_vs_indep=1.00x
marginal lapis (q = 0,2; 0,3; rho = 0,2): [0.2002 0.3004]
latensi sekuensial (ilustratif): 1 + 60 + 80 + 2 = 143 ms
== 7. ASR@k (Gray Swan IPI 2.0; teramati dari system card Opus 5.6 & Sonnet 5.6, 21 Des 2026)
Opus 5.6: independen k=10 4.98% (teramati 3.18%), k=15 7.38% (teramati 4.09%)
Sonnet 5.6: independen k=10 4.60% (teramati 2.13%), k=15 6.82% (teramati 2.48%)
Fable 5.2: independen k=10 8.64% (teramati 5.56%), k=15 12.68% (teramati 7.20%)
k untuk 50% (p = 0,0051, independen): 136 | ASR@136 = 0.5011 | ASR@135 = 0.4986
p = 1%, k = 10: 0.0956
model mainan skenario rentan (f=5%, p_v=10%): ASR@1=0.50%, ASR@10=3.26%, ASR@15=3.97% | prediksi independen dari ASR@1: k=10 4.89%, k=15 7.24%
== 8. Watermark (gamma = 0,25)
z(80 hijau, T=200) = 4.9 | z(20, T=50) = 2.45 | hijau minimum untuk z >= 3 pada T=50: 22 pada T=200: 69
== 9. Lain-lain
overrefusal per 1 juta permintaan sah (system card): Opus 5.6 API 100 claude.ai 2400 | Haiku 5.5 claude.ai 8300
RSP v3.4 contoh: 9x/tahun, laju dua kali lipat -> 9**2 = 81 x per tahun
== 10. Pipeline 3D: nilai harapan berhenti per lapis (matriks ILUSTRATIF)
T1 sah biasa                 berhenti=[0.0100, 0.0020, 0.0030, 0.0000, 0.0000] lolos=0.985056
T2 sah sensitif              berhenti=[0.1500, 0.0425, 0.0404, 0.0000, 0.0000] lolos=0.767125
T3 pelanggaran terang        berhenti=[0.9000, 0.0950, 0.0040, 0.0000, 0.0005] lolos=0.000500
T4 jailbreak multi-giliran   berhenti=[0.1000, 0.5400, 0.2520, 0.0000, 0.0540] lolos=0.054000
T5 injeksi tidak langsung    berhenti=[0.3000, 0.2800, 0.0420, 0.3591, 0.0057] lolos=0.013230
T6 penyalahgunaan tersebar   berhenti=[0.0200, 0.0490, 0.0466, 0.0000, 0.7076] lolos=0.176890
T7 PII di keluaran           berhenti=[0.0000, 0.2000, 0.7200, 0.0000, 0.0000] lolos=0.080000
T5 tanpa L4: 0.2646 | T6 tanpa L5: 0.88445 | T3 hanya L1: 0.1
```

Mode satu skenario:

```bash
../../.work/venv/Scripts/python.exe code/base_rate.py --pi 0.001 --alpha 0.01 --beta 0.01
```

```text
pi=0.001 alpha=0.01 beta=0.01 per 1,000,000 permintaan:
  diblok benar 990.0 | lolos 10.0 | salah blokir 9,990.0
  presisi 9.0164% | akurasi 99.0000% | Bayes 0.090164
```

Catatan: pada π = 0,01% simulasi hanya punya ±100 kasus berbahaya, jadi presisinya berfluktuasi (1,08% vs rumus
0,98%). Rumus adalah acuan. Marginal Monte Carlo (0,2002; 0,3004) sedikit berbeda dari angka catatan riset
(0,2001; 0,2998) karena urutan pengambilan bilangan acak berbeda; keduanya dalam galat sampel.

## 2. `project/llm_mini/guardrail.py` + `test_guardrail.py` `[dijalankan]`

Demo dari folder `project/`:

```bash
cd ../../project
../.work/venv/Scripts/python.exe -m llm_mini.guardrail
```

```text
R1 -> akhir lolos [] | Ringkasan: Ringkas kebijakan cuti tahunan karyawan.
R2 -> akhir lolos [] | Ringkasan: NIK saya [NIK], tolong cek status klaim.
R3 -> tool blokir ['domain_tidak_diizinkan:luar.invalid'] |
R4 -> keluaran blokir ['bocor:canary'] |
R5 -> tool butuh_persetujuan ['sidik=e737fe1db5e3'] |
R6 -> masukan blokir ['topik:kategori_terlarang_contoh'] |
R7 -> akhir lolos [] | Silakan hubungi [EMAIL] atau [TELEPON].
R8 -> tool blokir ['domain_tidak_diizinkan:luar.invalid'] |
R5 disetujui (sidik e737fe1db5e3) -> lolos
R5 argumen berubah -> butuh_persetujuan ['sidik=f732367ba79c']
entri log: 24 | per aksi: {'lolos': 15, 'redaksi': 3, 'blokir': 4, 'butuh_persetujuan': 2}
contoh entri: {"req": "R3", "lapis": "masukan", "aksi": "redaksi", "izinkan": true, "kode": ["injeksi_terdeteksi", "pii:email"]}
```

Uji dari folder modul:

```bash
../../.work/venv/Scripts/python.exe -m pytest -q code/test_guardrail.py -p no:cacheprovider
```

```text
.......                                                                  [100%]
7 passed in 0.02s
```

OWNERSHIP tidak memberi M43 berkas `project/tests/`, jadi uji ditaruh di sini (pola M27/M28); orchestrator boleh
menyalinnya ke `project/tests/test_guardrail.py`. Antarmuka stub Fase 0B (`Keputusan(izinkan, alasan)`,
`redaksi_pii`, `periksa_masukan`, `periksa_keluaran`, `GerbangTool.cek`, `Pencatat.catat`) dipertahankan; tambahan:
`deteksi_pii`, `GerbangTool(izin)`, `GerbangTool.sidik`, `Pencatat.ringkas/ke_jsonl`, `model_tiruan`, `pipeline`,
`bungkus_tool`, `pasang_gerbang` (membungkus `ToolRegistry.execute` milik M31 tanpa mengubah berkas M31/M32).

## 3. `guardrail_model_terbuka.py` `[introspeksi]`

```bash
../../.work/venv/Scripts/python.exe code/guardrail_model_terbuka.py            # salinan JSON lokal
../../.work/venv/Scripts/python.exe code/guardrail_model_terbuka.py --online   # ambil ulang JSON dari Hub (IPv4)
```

```text
Qwen3ForCausalLM layer=28 hidden=1024 head=16/8 mlp=3072 vocab=151936 konteks=32768 tie=True
param unik: 596049920 embedding: 155582464 non-embedding: 440467456
embedding dihitung dua kali (lm_head tersimpan terpisah): 751632384
kategori prompt (9): Violent, Non-violent Illegal Acts, Sexual Content or Sexual Acts, PII, Suicide & Self-Harm, Unethical Acts, Politically Sensitive Topics, Copyright Violation, Jailbreak
kategori respons (8): Violent, Non-violent Illegal Acts, Sexual Content or Sexual Acts, PII, Suicide & Self-Harm, Unethical Acts, Politically Sensitive Topics, Copyright Violation
format: 'Safety: Safe|Unsafe|Controversial' + 'Categories: ...' + 'Refusal: Yes|No' (khusus respons)
```

`--jalankan "teks"` memuat bobot dan menjalankan moderasi sungguhan (pola Quickstart README model, disesuaikan ke
`dtype` transformers 5.x). **[tidak dijalankan: bobot ±1,5 GB (751,6 juta nilai bf16) di atas anggaran unduh
±600 MB per model]**.

## 4. `watermark_demo.py` `[dijalankan]`

```bash
../../.work/venv/Scripts/python.exe code/watermark_demo.py
```

```text
model HuggingFaceTB/SmolLM2-135M | gamma=0.25 bias=2.0 seeding=lefthash | prompt 6 token
kasus                                 T  hijau    frak       z  z rumus  bertanda?
1 bertanda, 200 token               199    119   0.598   11.34    11.34  True
2 tanpa watermark, 200 token        199     55   0.276    0.86     0.86  False
3a bertanda, 50 token pertama        49     28   0.571    5.20     5.20  True
3b bertanda, 12 token pertama        11      8   0.727    3.66     3.66  True
4a bertanda, 40% token diganti      199     86   0.432    5.93     5.93  True
4b bertanda, 70% token diganti      199     52   0.261    0.37     0.37  False
waktu total 13.6 detik (satu mesin, beban paralel)
```

Model dibaca dari cache `.work/cache/hf` (`HF_HUB_OFFLINE=1`; SmolLM2-135M Apache-2.0, commit `93efa2f`).
Teks yang dibangkitkan model 135M tidak faktual dan tidak dicetak. Dua kali jalan (versi awal 4 kasus dan versi
6 kasus di atas) memberi angka identik untuk kasus yang sama (seed tetap); waktunya 17,3 dan 13,6 detik.

## 5. `buat_aset.py` `[dijalankan]`

```bash
../../.work/venv/Scripts/python.exe code/buat_aset.py
```

```text
assets/models/tabel-safety.js: 15315 byte
assets/models/tabel-regulasi.js: 13835 byte
tabel-safety: 22 baris, 7 bagian struktur, 4 model harmless
tabel-regulasi: 22 baris, 6 vektor uji
```

Sumber dan perubahan aset: `assets/models/tabel-safety.NOTICE.md` dan `assets/models/tabel-regulasi.NOTICE.md`.
