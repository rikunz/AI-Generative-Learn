# Kode pendamping M32 — Agent: Loop, Memori & Keandalan

Semua skrip dijalankan di mesin pembuat kursus (Windows 11, Python 3.12, CPU) pada 26 Des 2026. Keluaran di bawah
disalin dari terminal apa adanya; angka yang sama dipakai di halaman modul. Label tingkat verifikasi mengikuti
`_swarm/CURRICULUM.md` §5. Tidak ada training di modul ini.

| Berkas | Label | Isi |
|---|---|---|
| `angka_m32.py` | [dijalankan] | semua angka turunan di prosa: token kumulatif, pⁿ, verifikasi, half-life, pass^k, injeksi, DP graf keadaan, fit METR, jejak |
| `keandalan_sim.py` | [dijalankan] | rumus keandalan berantai vs Monte Carlo (RNG mulberry32 kursus, seed 32) |
| `agent_sdk_contoh.py` | [dijalankan] dengan model tiruan; panggilan API nyata [tidak dijalankan: butuh kunci API berbayar] | OpenAI Agents SDK 0.30.0: loop, `max_turns`, persetujuan manusia (approve dan reject) |
| `buat_aset_time_horizon.py` | [dijalankan] | mengemas data METR dari sidecar R32 menjadi `assets/models/time-horizon-data.js` |
| `test_agent.py` | [dijalankan] (pytest, < 1 detik) | uji `project/llm_mini/agent.py`; orchestrator boleh menyalinnya ke `project/tests/` |
| `../../../project/llm_mini/agent.py` | [dijalankan] | loop agent minimal milik M32 (demo `python -m llm_mini.agent`) |

Waktu jalan di bawah adalah satu mesin dengan beban paralel (beberapa agent lain berjalan bersamaan); ulangi bisa berbeda.

## 1. Loop agent proyek benang merah — `project/llm_mini/agent.py` [dijalankan]

Dibangun di atas `project/llm_mini/tools.py` (M31): eksekusi tool lewat `ToolRegistry.execute` (tool tak dikenal,
argumen tak sah, dan exception menjadi teks error untuk model), riwayat dengan format pesan netral M31. Tambahan M32:
ringkasan pikiran per putaran, detektor tool call identik (`batas_ulang`), anggaran token, dan `simpan_jejak` (JSON Lines).
Antarmuka publik stub tetap: `HasilAgent(status, jawaban, putaran=0, jejak=[])` dan
`jalankan_agent(model, tools, tugas, batas_putaran=10, batas_ulang=3, anggaran_token=50_000)`.

```bash
cd project
../.work/venv/Scripts/python.exe -m llm_mini.agent
```

```text
berhasil -> selesai | putaran 3 | USD Rp16.250; EUR Rp17.600 (data tiruan).
    1 kurs {'mata_uang': 'USD'} -> {"rupiah": 16250} | konteks ~ 21
    2 kurs {'mata_uang': 'EUR'} -> {"rupiah": 17600} | konteks ~ 97
    3 None None -> None | konteks ~ 174
berputar -> pengulangan | putaran 3 | None
    1 kurs {'mata_uang': 'JPY'} -> Error saat menjalankan kurs (KeyError) | konteks ~ 19
    2 kurs {'mata_uang': 'JPY'} -> Error saat menjalankan kurs (KeyError) | konteks ~ 100
    3 kurs {'mata_uang': 'JPY'} -> (dihentikan: panggilan identik ke-3) | konteks ~ 181
batas -> batas_putaran | putaran 6 | None
    1 cari_web {'kueri': 'kursus-x versi 1'} -> 3 hasil, tanpa angka versi | konteks ~ 22
    2 cari_web {'kueri': 'kursus-x versi 2'} -> 3 hasil, tanpa angka versi | konteks ~ 102
    3 cari_web {'kueri': 'kursus-x versi 3'} -> 3 hasil, tanpa angka versi | konteks ~ 183
    4 cari_web {'kueri': 'kursus-x versi 4'} -> 3 hasil, tanpa angka versi | konteks ~ 263
    5 cari_web {'kueri': 'kursus-x versi 5'} -> 3 hasil, tanpa angka versi | konteks ~ 343
    6 cari_web {'kueri': 'kursus-x versi 6'} -> 3 hasil, tanpa angka versi | konteks ~ 423
anggaran -> anggaran_token | putaran 2 | None
    1 cari_web {'kueri': 'kursus-x versi 1'} -> 3 hasil, tanpa angka versi | konteks ~ 22
    2 cari_web {'kueri': 'kursus-x versi 2'} -> 3 hasil, tanpa angka versi | konteks ~ 102
skenario D M31 lewat jalankan_agent -> pengulangan pada putaran 3 (run_loop M31: batas putaran)
```

Catatan: error tool memakai kebijakan M31 (`ToolRegistry.execute` menyamarkan exception biasa menjadi
"Error saat menjalankan kurs (KeyError)" supaya detail internal tidak bocor ke konteks model). Sketsa riset R32 §4.1
menampilkan `{"error": "KeyError('JPY')"}` karena memanggil fungsi langsung; angka "konteks ~" juga berbeda karena
format pesannya kini format netral M31, bukan format sketsa.

Uji:

```bash
cd modules/m32-agent
../../.work/venv/Scripts/python.exe -m pytest -q code/test_agent.py -p no:cacheprovider
```

```text
..........                                                               [100%]
10 passed in 0.05s
```

## 2. Keandalan berantai — `keandalan_sim.py` [dijalankan]

```bash
cd modules/m32-agent
../../.work/venv/Scripts/python.exe code/keandalan_sim.py
```

```text
     p     n    d  r |  berhasil    salah  berhenti    E[pgl]  E[biaya] | MC berhasil MC salah MC henti    MC pgl | maks |z|
  0.99   100  0.0  0 |  0.366032 0.633968  0.000000   100.000   100.000 |      0.3695   0.6306   0.0000   100.000 | 1.00
  0.99   100  0.9  1 |  0.896677 0.095255  0.008068   100.497   120.596 |      0.8964   0.0947   0.0089   100.469 | 1.32
  0.95    20  0.8  2 |  0.810012 0.188709  0.001279    20.819    24.983 |      0.8083   0.1905   0.0013    20.817 | 0.64
   0.9    10  1.0  3 |  0.999000 0.000000  0.001000    11.105    13.326 |      0.9990   0.0000   0.0010    11.110 | 0.23
 0.999  1000  0.5  1 |  0.606152 0.393599  0.000250  1000.375  1200.450 |      0.6050   0.3950   0.0000  1000.515 | 0.71
   0.8     5  0.0  2 |  0.327680 0.672320  0.000000     5.000     5.000 |      0.3245   0.6755   0.0000     5.000 | 0.96
p untuk 50%: n=10: 0.933033, n=100: 0.993092, n=1000: 0.999307
p' satu ulangan (p=0,99; d=0,9) = 0.99891
semua selisih MC - rumus < 4 galat baku; waktu 5.8 dtk
```

Kolom MC identik dengan tabel riset R32 §7.3 (seed 32) dan dengan mode simulasi Lab 32.3, karena urutan undiannya sama
(satu `uniform()` untuk "langkah benar?", lalu satu lagi untuk "terdeteksi?" hanya bila gagal).

## 3. OpenAI Agents SDK dengan model tiruan — `agent_sdk_contoh.py` [dijalankan]

`openai-agents` tidak ada di venv bersama kursus, jadi skrip dijalankan di venv sekali-pakai. `uv` memasangnya dari
cache tanpa jaringan (paket sudah diunduh riset R32): `openai-agents` 0.30.0, `openai` 3.76.1, `pydantic` 2.14.4, `mcp` 2.4.1.

```bash
uv venv .work/scratch/build-M32/venv --python 3.12
uv pip install --python .work/scratch/build-M32/venv/Scripts/python.exe "openai-agents==0.30.0"
.work/scratch/build-M32/venv/Scripts/python.exe modules/m32-agent/code/agent_sdk_contoh.py
```

```text
A 1 USD = Rp16.250; 1 EUR = Rp17.600. [1, 3, 5] ['ToolCallItem', 'ToolCallOutputItem', 'ToolCallItem', 'ToolCallOutputItem', 'MessageOutputItem']
B Max turns (3) exceeded 3
C ['ToolApprovalItem'] None
C' Email terkirim. ['ToolCallItem', 'ToolApprovalItem', 'ToolCallOutputItem', 'MessageOutputItem']
D Pengiriman dibatalkan. ['ToolCallItem', 'ToolApprovalItem', 'ToolCallOutputItem', 'MessageOutputItem'] ['Tool execution was not approved.']
```

- A: panjang masukan model 1 → 3 → 5 item (tool call + hasil per putaran), sesuai rumus token kumulatif.
- B: `max_turns=3` terlampaui → `MaxTurnsExceeded`.
- C/C': `needs_approval=True` menjeda run dengan `ToolApprovalItem`; run dilanjutkan dari `RunState` sesudah `approve`.
- D (diuji builder; R32 §15 butir 7 mencatatnya belum diuji): sesudah `reject` tanpa `rejection_message`, model menerima
  hasil tool `"Tool execution was not approved."`.

Signature yang dipakai di kartu fungsi halaman dicek dengan `inspect.signature` di venv yang sama (26 Des 2026):
`Runner.run(..., max_turns: int | None = 10, ...)`, `function_tool(..., needs_approval=False, ...)`,
`RunState.approve(approval_item, always_approve=False)`,
`RunState.reject(approval_item, always_reject=False, *, rejection_message=None)`, `set_tracing_disabled(disabled: bool)`.
Dokumentasi tracing SDK (dibaca 26 Des 2026) menulis "Tracing is enabled by default"; contoh ini mematikannya.

## 4. Aset `time-horizon-data` — `buat_aset_time_horizon.py` [dijalankan]

```bash
cd modules/m32-agent
../../.work/venv/Scripts/python.exe code/buat_aset_time_horizon.py
```

```text
OLS 14 titik frontier sejak 2023: doubling 128.743 hari (METR from_2023_on 128.744)
TH1.1: 26 model, 2019-02-14 s.d. 2026-04-07; di atas 16 jam: ['Claude Mythos Preview (early)']
Q4 2026: 15 model; tren 2024-05-13 -> 2026-09-03
ditulis assets/models/time-horizon-data.js (8,505 byte)
```

Sumber, lisensi (TH1.1: CC BY 4.0, atribusi METR; seri Q4 2026: lisensi tidak dinyatakan, overlay opsional), dan
perubahan: `assets/models/time-horizon-data.NOTICE.md`.

## 5. Semua angka turunan di prosa — `angka_m32.py` [dijalankan]

```bash
cd modules/m32-agent
../../.work/venv/Scripts/python.exe code/angka_m32.py
```

```text

== 1. Token masukan kumulatif tanpa compaction
n= 10: total masukan   110,750  putaran terakhir  18,950  total keluaran  2,500
n= 30: total masukan   857,250  putaran terakhir  53,950  total keluaran  7,500
n=100: total masukan 8,982,500  putaran terakhir 176,450  total keluaran 25,000
jendela 200.000 terlewati pada putaran 114 (masukan 200,950; putaran 113: 199,200)
jendela 1.000.000 terlewati pada putaran 571; total masukan s.d. putaran 570: 285,612,750
cache kasar n=30: setara 134,280 token harga penuh; 6.38x lebih murah
satu pemanggilan 3.200 token vs agent 30 putaran: 267.9x token masukan
langkah agentik berbatas 5 putaran di dalam alur kerja: paling banyak 33,500 token masukan
cocok dengan sidecar token_kumulatif: 4 baris
Gambar 32.2, tiga putaran pertama: [3200, 4950, 6700]
kuis: S+u=2000, a+o=1000, n=10 -> 65000
o = 40 (path + ringkasan) vs o = 1.500, 30 putaran: 222,150 vs 857,250 token -> 3.86x lebih sedikit

== 2. Keandalan berantai p^n
p=0.9: n=3: 0.729  n=10: 0.348678  n=12: 0.28243  n=50: 0.00515378  n=100: 2.65614e-05  n=1000: 1.74787e-46
p=0.95: n=3: 0.857375  n=10: 0.598737  n=12: 0.54036  n=50: 0.076945  n=100: 0.00592053  n=1000: 5.29182e-23
p=0.98: n=3: 0.941192  n=10: 0.817073  n=12: 0.784717  n=50: 0.36417  n=100: 0.13262  n=1000: 1.68297e-09
p=0.99: n=3: 0.970299  n=10: 0.904382  n=12: 0.886385  n=50: 0.605006  n=100: 0.366032  n=1000: 4.31712e-05
p=0.999: n=3: 0.997003  n=10: 0.990045  n=12: 0.988066  n=50: 0.951206  n=100: 0.904792  n=1000: 0.367695
p untuk target 0.5: n=10: 0.933033  n=20: 0.965936  n=100: 0.993092  n=1000: 0.999307
p untuk target 0.8: n=10: 0.977933  n=20: 0.988905  n=100: 0.997771  n=1000: 0.999777
aproksimasi e^(-n(1-p)) n=100 p=0.99: 0.3679 (eksak 0.3660)
n(1-p) untuk 50%: ln 2 = 0.6931

== 3. Verifikasi dengan deteksi d dan r percobaan ulang
p'=0.99+(1-0.99)*0.9*0.99 = 0.99891
p'=0.95+(1-0.95)*0.8*0.95 = 0.988
p'=0.9+(1-0.9)*0.5*0.9 = 0.945
p'=0.9+(1-0.9)*0.8*0.9 = 0.972
0.99891^100 = 0.8967
dekomposisi: 1 langkah 0,9 | 10 x 0,99 tanpa verifikasi 0.904382 | dengan verifikasi 0.989153
CI 95% skor 0,70 pada 500 tugas: +/- 0.0402
p=0.99 n=100 d=0.0 r=0: berhasil 0.3660 salah-diam 0.6340 berhenti 0.00000 E[panggilan] 100.00 E[biaya] 100.00 c=0.990000
p=0.99 n=100 d=0.9 r=1: berhasil 0.8967 salah-diam 0.0953 berhenti 0.00807 E[panggilan] 100.50 E[biaya] 120.60 c=0.998910
p=0.95 n=20 d=0.8 r=2: berhasil 0.8100 salah-diam 0.1887 berhenti 0.00128 E[panggilan] 20.82 E[biaya] 24.98 c=0.989520
p=0.9 n=10 d=1.0 r=3: berhasil 0.9990 salah-diam 0.0000 berhenti 0.00100 E[panggilan] 11.11 E[biaya] 13.33 c=0.999900
p=0.999 n=1000 d=0.5 r=1: berhasil 0.6062 salah-diam 0.3936 berhenti 0.00025 E[panggilan] 1000.38 E[biaya] 1200.45 c=0.999499
p=0.8 n=5 d=0.0 r=2: berhasil 0.3277 salah-diam 0.6723 berhenti 0.00000 E[panggilan] 5.00 E[biaya] 5.00 c=0.800000
latihan: c target 0.998947 -> d = 0.9037; cek 0.900000
tambahan panggilan p=0.9 d=1 r=3 n=10: 11.05%

== 4. Model laju gagal konstan (Ord 2025) dan pass^k
T80/T50 = ln(1/0.8)/ln 2 = 0.3219
T90/T50 = ln(1/0.9)/ln 2 = 0.1520
T99/T50 = ln(1/0.99)/ln 2 = 0.0145
T50 = 60 menit -> p per menit = 2^(-1/60) = 0.988514
T50 = 2400 menit -> p per menit = 2^(-1/2400) = 0.999711
kuis T50=10 jam -> T80 = 3.22 jam
pass^8 seragam 0.61: 0.0192; dua tugas (1,0 dan 0,22): pass^1 0.61 pass^8 0.5000
pass^3 untuk p=0,8: 0.512; pass@3: 0.992

== 5. Peluang minimal satu injeksi berhasil, ASR 1% per dokumen
N=   10: 1 - 0.99^N = 0.09562; harapan sukses 0.1
N=  100: 1 - 0.99^N = 0.63397; harapan sukses 1.0
N=  300: 1 - 0.99^N = 0.95096; harapan sukses 3.0
N= 1000: 1 - 0.99^N = 0.99996; harapan sukses 10.0

== 6. Graf keadaan agent: DP eksak (putaran dihitung saat masuk Bertindak)
default T=10                         P(selesai) 0.862552  P(batas) 0.137448  E[putaran|selesai] 3.9621
default T=30                         P(selesai) 0.997403  P(batas) 0.002597  E[putaran|selesai] 5.4775
jarang memeriksa (A->B 0.9) T=10     P(selesai) 0.262576  P(batas) 0.737424  E[putaran|selesai] 5.2491
periksa kuat (selesai 0.6) T=10      P(selesai) 0.988471  P(batas) 0.011529  E[putaran|selesai] 2.6611
tanpa kondisi selesai (0.0) T=20     P(selesai) 0.000000  P(batas) 1.000000  E[putaran|selesai] nan
default T=1   P(selesai) 0.180000  P(batas) 0.820000  E[putaran|selesai] 1.0000
default T=5   P(selesai) 0.629260  P(batas) 0.370740  E[putaran|selesai] 2.6097
default T=20  P(selesai) 0.981108  P(batas) 0.018892  E[putaran|selesai] 5.1704
default T=50  P(selesai) 0.999951  P(batas) 0.000049  E[putaran|selesai] 5.5531
Mengamati->Bertindak 0.8 T=10: P(selesai) 0.461385  P(batas) 0.538615  E 4.9928
Mengamati->Bertindak 0.85 T=10: P(selesai) 0.368994  P(batas) 0.631006  E 5.1215
Mengamati->Bertindak 0.95 T=10: P(selesai) 0.140270  P(batas) 0.859730  E 5.3754

== 7. Data METR TH1.1 (sidecar, CC BY 4.0) dan seri Q4 2026
14 titik frontier sejak 2023 dengan p50 <= 960 menit: GPT-4, GPT-4 (1106), GPT-4o, Claude 3.5 Sonnet (Jun 2024), o1-preview, Claude 3.5 Sonnet (Okt 2024), o1, Claude 3.7 Sonnet, o3, GPT-5, Gemini 3 Pro, Claude Opus 4.5, GPT-5.2, Claude Opus 4.6
OLS log2(p50) ~ hari: kemiringan 0.007767/hari -> doubling 128.74 hari (METR from_2023_on 128.744)
di atas 16 jam: [('Claude Mythos Preview (early)', 1044.78, 17.41)]
rasio p80/p50 untuk 23 model sejak 2023: median 0.189, min 0.097 (Claude Opus 4.6), maks 0.250 (o3)
fit logistik: T80/T50 = 2^(-ln4/b1); rasio 0,189 -> ln4/b1 = 2.404 -> b1 = 0.577
  GPT-4                            2023-03-14  p50     3.99 menit =   0.07 jam  CI 1.93-8.0 menit = 0.0-0.1 jam
  Claude 3.7 Sonnet                2025-02-24  p50    60.39 menit =   1.01 jam  CI 33.01-104.23 menit = 0.6-1.7 jam
  GPT-5                            2025-08-07  p50   203.01 menit =   3.38 jam  CI 112.64-405.55 menit = 1.9-6.8 jam
  Claude Opus 4.6                  2026-02-05  p50   718.81 menit =  11.98 jam  CI 316.69-3633.79 menit = 5.3-60.6 jam
  Claude Mythos Preview (early)    2026-04-07  p50  1044.78 menit =  17.41 jam  CI 508.88-3304.26 menit = 8.5-55.1 jam
  Q4 GPT-5            p50 180.56 menit = 3.01 jam, CI 1.6-5.6 jam
  Q4 GPT-6 Astra      p50 2416.33 menit = 40.27 jam, CI 13.2-2645.0 jam
  Q4 Claude Opus 5.5  p50 2337.38 menit = 38.96 jam, CI 11.9-1252.9 jam
doubling Q4: 3.61275 bulan = 110.0 hari; cek dari dua titik tren: 110.0 hari
ekstrapolasi naif 1643,2 -> 12.000 menit: 2.868 kali lipat x 110.0 hari = 315 hari -> 2027-07-15

== 8. Jejak agent: konteks_masuk dihitung ulang dari S + u + jumlah(a + o)
B1: 4 putaran, konteks [2460, 2640, 2800, 2950] -> akhir 3000; total masukan 10,850
B2: 5 putaran, konteks [2450, 2535, 2775, 2880, 2960] -> akhir 3015; total masukan 13,600
B3: 7 putaran, konteks [2440, 2580, 2770, 2885, 3015, 3180, 3250] -> akhir 3310; total masukan 20,120
G1: 8 putaran, konteks [2445, 2795, 3145, 3495, 3845, 4190, 4540, 4885] -> akhir 5235; total masukan 29,340
G2: 3 putaran, konteks [2440, 2550, 2645] -> akhir 2690; total masukan 7,635
G3: 3 putaran, konteks [2450, 2890, 3075] -> akhir 3115; total masukan 8,415

Semua pemeriksaan lolos.
```
