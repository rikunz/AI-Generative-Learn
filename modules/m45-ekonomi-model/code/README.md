# Kode pendamping M45 — Ekonomi LLM & Memilih Model

Semua skrip memakai Python 3.12.10 dari venv kursus (`.work/venv`) dan dijalankan dari **root proyek**. Tidak ada training,
tidak ada model, tidak ada API berbayar: isinya hitungan biaya dari tabel harga bertanggal (dibaca dari halaman resmi
vendor pada 24 Des 2026), simulasi Monte Carlo kecil, dan penghitungan token dengan tokenizer publik. Keluaran di bawah
adalah keluaran nyata pada **26 Des 2026** di laptop pembuat kursus (i7-12700H, Windows 11), dengan agent lain berjalan
paralel. Di Windows set `PYTHONIOENCODING=utf-8` agar karakter ×, → tercetak benar.

| Berkas | Isi | Tingkat |
|---|---|---|
| `buat_aset.py` | pembuat aset `assets/models/harga-snapshot.js` dari sidecar riset R45 | `[dijalankan]`, < 1 detik |
| `validasi_harga.py` | setiap baris tabel harga wajib punya URL https dan tanggal baca; harga masuk akal; tarif long ≥ short | `[dijalankan]`, < 1 detik |
| `simulasi_routing.py` | Monte Carlo routing dengan router tak sempurna vs selalu-mahal/selalu-murah, dibanding nilai analitik | `[dijalankan]`, < 2 detik |
| `token_banding.py` | jumlah token teks yang sama dengan r50k, cl100k, o200k (tiktoken) dan harga per teks setara | `[dijalankan]`, ±1–10 detik (memuat cache BPE) |
| `test_cost.py` | 34 uji pytest untuk `project/llm_mini/cost.py` (27 vektor riset + grid permukaan biaya + semantik ambang) | `[dijalankan]`, < 2 detik |
| `../../../project/llm_mini/cost.py` | kalkulator biaya proyek benang merah (pemilik M45; dipakai M46) | `[dijalankan]` (demo + doctest) |
| sketsa usage → biaya (di halaman, `#s-proyek-cost`) | mengubah field `usage` respons API menjadi biaya | `[tidak dijalankan: butuh API berbayar dan kunci API]` |

Lab di halaman memakai fungsi JavaScript `hitungBiaya()` dengan semantik yang sama persis; `VAI.m45.selftest()` memeriksa
84 baris terhadap vektor uji yang sama (semua lolos, 26 Des 2026).

## 1. `python code/buat_aset.py`

```bash
.work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\buat_aset.py
```

```text
model 15 | pengubah 16 | seri 7 | aider 69 (berbiaya 51) | aturan 11 | vektor pemilih 6
tulis assets/models/harga-snapshot.js: 40,810 byte; sha256 JSON c88da425649a71b2
```

Aset hanya mengemas sidecar `research/data/R45-ekonomi-model.json`; tambahan builder: syarat mesin aturan pemilih model
(dari tabel R45 §7.5) dan metadata. Sumber dan lisensi: `assets/models/harga-snapshot.NOTICE.md`.

## 2. `python code/validasi_harga.py [berkas]`

```bash
.work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\validasi_harga.py
```

```text
harga-snapshot.js: 15 baris, 0 masalah
vendor: Anthropic, DeepSeek, Google, OpenAI, xAI | tanggal baca: 2026-12-24
rasio output/input yang muncul: [3.0, 4.0, 5.0]
uji negatif: ['x: url hilang/tidak https', 'x: tanggal_baca bukan YYYY-MM-DD', 'x: cache read > input', 'x: output < input (cek ulang)', 'x: ambang tanpa tarif long', 'x: ambang tanpa keterangan inklusif/eksklusif']
```

Dengan sidecar riset sebagai argumen (`research\data\R45-ekonomi-model.json`) hasilnya sama: 15 baris, 0 masalah. Kode keluar
1 bila ada masalah, jadi skrip ini bisa dipasang di CI sebelum tabel harga baru dipakai. Riset mencatat 5 masalah pada uji
negatif; skrip ini menambah satu pemeriksaan (jenis ambang inklusif/eksklusif wajib tertulis), jadi 6.

## 3. `python code/simulasi_routing.py`

```bash
.work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\simulasi_routing.py
```

```text
akurasi router 1.0: mutu_selalu_mahal=0.9403, biaya_selalu_mahal=0.2000, mutu_selalu_murah=0.7854, biaya_selalu_murah=0.0100, mutu_routing=0.9190, biaya_routing=0.0668
   analitik: mutu_routing=0.9200, biaya_routing=0.0670, biaya relatif thd selalu-mahal=0.335
akurasi router 0.9: mutu_selalu_mahal=0.9403, biaya_selalu_mahal=0.2000, mutu_selalu_murah=0.7854, biaya_selalu_murah=0.0100, mutu_routing=0.9085, biaya_routing=0.0745
   analitik: mutu_routing=0.9086, biaya_routing=0.0746, biaya relatif thd selalu-mahal=0.373
akurasi router 0.7: mutu_selalu_mahal=0.9403, biaya_selalu_mahal=0.2000, mutu_selalu_murah=0.7854, biaya_selalu_murah=0.0100, mutu_routing=0.8859, biaya_routing=0.0895
   analitik: mutu_routing=0.8858, biaya_routing=0.0898, biaya relatif thd selalu-mahal=0.449
```

Angka Monte Carlo (numpy `default_rng(0)`, 100.000 tugas) identik dengan riset R45 §4.4; nilai analitik dari
`cost.routing_tak_sempurna` dipakai Lab Hemat Routing di halaman.

## 4. `python code/token_banding.py`

```bash
.work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\token_banding.py
```

```text
tiktoken 0.14.0 | karakter: {'id': 315, 'en': 316, 'angka': 110}
tokenizer      id   en  angka   id/en  id vs o200k
r50k_base     114   62     51   1.839        1.676
cl100k_base    90   62     54   1.452        1.324
o200k_base     68   62     52   1.097        1.000
teks Indonesia: r50k butuh 67.6% token lebih banyak daripada o200k → $1,00/1M token setara $1.676 per 1M 'token o200k'
```

Teks berbeda dari paragraf riset (R45 §2.3: r50k 164, cl100k 122, o200k 91 token pada paragraf 476 karakter), jadi rasionya
juga berbeda (1,68× vs 1,80×). Butuh berkas BPE tiktoken di cache lokal; tanpa jaringan dan tanpa cache, `get_encoding`
gagal.

## 5. `project/llm_mini/cost.py` dan `pytest`

```bash
.work\venv\Scripts\python.exe -I project\llm_mini\cost.py
.work\venv\Scripts\python.exe -I -m doctest -v project\llm_mini\cost.py
.work\venv\Scripts\python.exe -m pytest -q modules\m45-ekonomi-model\code\test_cost.py
```

```text
15 model dari harga-snapshot.js; tanggal baca 2026-12-24
contoh B claude-opus-5-6   $0.209000  keluaran 86.1%  tarif short
contoh B gpt-6.3-astra     $0.418000  keluaran 86.1%  tarif short
contoh B claude-haiku-5-5  $0.005450  keluaran 82.6%  tarif short
contoh B deepseek-flash    $0.012570  keluaran 85.9%  tarif short
tebing Astra 272,000 token input: $2.376000 (short)
tebing Astra 272,001 token input: $4.652016 (long)
per tugas A/B: 0.05556 0.03333
routing p=0,7 r=20: {'biaya_relatif': 0.335, 'hemat': 0.665} | router 90%: {'biaya_relatif': 0.373, 'hemat': 0.627, 'mutu': 0.9086, 'porsi_ke_hemat': 0.66}
impas 8×H100 vs $0,2625/1M: F $25,053.6/bulan, utilisasi impas 163.0%, mungkin=False

5 tests in 28 items.
5 passed and 0 failed.
Test passed.

..................................                                       [100%]
34 passed in 0.07s
```

Antarmuka stub orchestrator dipertahankan: field `HargaModel(nama, input_per_1M, output_per_1M, cache_baca_per_1M=None,
cache_tulis_per_1M=None, ambang=None, inklusif=True)` dan signature `biaya_permintaan`, `biaya_per_tugas`, `impas_host`.
Field tambahan berdefault (tarif long, batch, fast, latar, offpeak, vendor, konteks, URL, tanggal) dan fungsi tambahan
(`RincianBiaya`, `muat_tabel`, `harga_setara_tokenizer`, `harga_campuran`, `hemat_routing`, `routing_tak_sempurna`,
`biaya_kaskade`, `biaya_host_per_1M`) diletakkan di belakang. Catatan: default stub `inklusif=True` berarti "≥"; ambang
OpenAI dan Anthropic memakai ">", jadi buat `HargaModel` lewat `muat_tabel` atau isi `inklusif=False` secara eksplisit.

`test_cost.py` tidak tercantum di OWNERSHIP, jadi disimpan di folder ini (pola M27/M28/M30); orchestrator boleh
membungkusnya ke `project/tests/test_cost.py`. Uji membaca tabel dan vektor dari aset kursus, bukan dari `research/`
(kecuali satu uji yang membandingkan `muat_tabel(sidecar)` dengan `muat_tabel(aset)` dan melewatinya bila sidecar tidak ada).
