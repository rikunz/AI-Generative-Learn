# M44 · Kode pendamping

Semua skrip memakai Python 3.12 dan hanya pustaka standar, kecuali `introspeksi_sdk.py` (butuh tiga SDK vendor di
venv terpisah) dan `contoh_api_tiga_vendor.py` (butuh kunci API berbayar; tidak dijalankan). Tidak ada training di
modul ini. Jalankan dari folder `modules/m44-frontier-2026`. Di Windows, set `PYTHONIOENCODING=utf-8` bila keluaran
dipipa (teks memuat "–", "≈", "×").

| Berkas | Tingkat verifikasi | Isi |
|---|---|---|
| `buat_aset.py` | [dijalankan] | kemas sidecar R44 menjadi `assets/models/frontier-data.js` (+ 3 koreksi teks terdokumentasi), hitung ulang vektor uji R44 §7 |
| `validasi_frontier.py` | [dijalankan] | tolak baris tanpa URL http(s), tanggal kalender sah, atau label/status sah; uji negatif |
| `selisih_eci.py` | [dijalankan] | selisih waktu garis depan bobot terbuka vs tertutup dari CSV ECI Epoch (CC BY 4.0) |
| `hitung_angka.py` | [dijalankan] | semua hitungan yang dikutip prosa: perplexity, rasio aktif MoE, 6ND, harga campuran, peluang menang Arena, token per tugas, laju rilis |
| `introspeksi_sdk.py` | [introspeksi] | signature `responses.create`, `messages.create`, `generate_content` tanpa memanggil API |
| `contoh_api_tiga_vendor.py` | [tidak dijalankan: butuh kunci API berbayar] | bentuk pemanggilan dasar tiga API frontier; hanya dicek `py_compile` |

Keluaran di bawah adalah keluaran nyata di mesin pembuat kursus (Windows 11, Python 3.12.10), 26 Des 2026.

## 1. Aset `frontier-data` — `[dijalankan]`

```bash
../../.work/venv/Scripts/python.exe -I code/buat_aset.py
```

```text
ditulis assets/models/frontier-data.js (106.9 kB); koreksi: ['K049', 'K095', 'K096']
  enam: rata alasan 3-4 terbuka/tertutup: (2.0, 0.1667)
  enam: rata alasan 5-6 terbuka/tertutup: (1.5, 2.0)
  enam: total per keluarga: [11, 7, 8, 7, 11, 8]
  matriks: status per vendor: {'OpenAI': {'tidak': 3, 'singkat': 2, 'rinci': 2}, 'Anthropic': {'tidak': 2, 'singkat': 3, 'rinci': 2}, 'Google': {'singkat': 5, 'tidak': 1, 'rinci': 1}, 'OpenAI (bobot terbuka)': {'rinci': 5, 'singkat': 2}, 'DeepSeek': {'rinci': 4, 'singkat': 1, 'tidak': 2}, 'Moonshot': {'rinci': 4, 'singkat': 1, 'tidak': 2}, 'Z.ai': {'rinci': 4, 'singkat': 1, 'tidak': 2}, 'Alibaba Qwen': {'rinci': 2, 'tidak': 3, 'singkat': 2}}
  matriks: 'tidak' inti per vendor: {'OpenAI': 3, 'Anthropic': 2, 'Google': 1, 'OpenAI (bobot terbuka)': 0, 'DeepSeek': 1, 'Moonshot': 1, 'Z.ai': 1, 'Alibaba Qwen': 1}
  matriks: porsi 'tidak': 15/56 = 0.2679
  linimasa: baris per vendor: {'DeepSeek': 5, 'OpenAI': 17, 'Google': 18, 'Anthropic': 20, 'Meta': 1, 'Alibaba': 4, 'Moonshot': 2, 'Z.ai': 2, 'MiniMax': 1, 'Mistral': 1}
  linimasa: median jeda 2025 (hari, n tanggal): (16, 18)
  linimasa: median jeda 1 Jul-24 Des 2026: (6.0, 21)
  linimasa: terbaru per 2026-10-01: ['GPT-6.1 Sol', 'Claude Sonnet 5.5', 'Gemini 3.8 Flash (GA)']
  linimasa: terbaru per 2026-12-24: ['GPT-6.3 Astra', 'Claude Opus 5.6 / Sonnet 5.6', 'Gemini Helium (GA)']
  tier: rasio harga Astra:Luna: (80.0, 80.0)
  tier: campuran 3:1 Astra, Haiku: (16.0, 0.2)
  tier: selisih ECI Astra-Luna: 17.8
  tier: pWin Astra-Luna: 0.6553
  tier: pWin Fable-Haiku: 0.6154
  tier: rasio Carbon:Helium (input): 2.6667
  kuis: kunci 15 soal: ['resmi', 'terukur', 'spekulasi', 'resmi', 'terukur', 'spekulasi', 'resmi', 'terukur', 'spekulasi', 'resmi', 'terukur', 'spekulasi', 'resmi', 'terukur', 'spekulasi']
  kuis: skor bila semua 'resmi': 5
  kuis: skor bila resmi/terukur tertukar: 5
  kuis: label seluruh tabel: {'resmi': 71, 'spekulasi': 20, 'terukur': 21}
  kuis: label klaim kuis: {'resmi': 24, 'spekulasi': 14, 'terukur': 7}
exit=0
```

Semua angka cocok dengan vektor uji R44 §7 (`research/R44-frontier-2026.md`) dan dengan `VAI.m44.selftest()` di halaman
(35 baris, semuanya lolos). Koreksi K049, K095, K096 dijelaskan di `assets/models/frontier-data.NOTICE.md`.

## 2. Validator — `[dijalankan]`

```bash
../../.work/venv/Scripts/python.exe -I code/validasi_frontier.py ../../assets/models/frontier-data.js
../../.work/venv/Scripts/python.exe -I code/validasi_frontier.py ../../research/data/R44-frontier-2026.json
../../.work/venv/Scripts/python.exe -I code/validasi_frontier.py ../../assets/models/frontier-data.js --uji-negatif
```

```text
# aset
klaim: 112 baris; label: {'resmi': 71, 'spekulasi': 20, 'terukur': 21}; kuis: 45
matriks: 8 vendor; linimasa: 71 rilis; tier: 13 model
OK: setiap baris punya URL, tanggal, dan label/status yang sah
exit=0
# sidecar riset
klaim: 112 baris; label: {'resmi': 71, 'spekulasi': 20, 'terukur': 21}; kuis: 45
matriks: 8 vendor; linimasa: 71 rilis; tier: 13 model
OK: setiap baris punya URL, tanggal, dan label/status yang sah
exit=0
# uji negatif (K001 label "rumor", K002 URL tanpa skema, K003 tanggal "26-04-2026")
["K001: label 'rumor' di luar ['resmi', 'spekulasi', 'terukur']", 'K002: URL tidak sah', 'K003: tanggal_sumber tidak sah']
exit=0
```

## 3. Selisih garis depan terbuka vs tertutup — `[dijalankan]`

Data: `https://epoch.ai/data/eci_scores.csv` (CC BY 4.0, atribusi Epoch AI). Snapshot kursus = unduhan riset R44 dan
verifikatornya, 24 Des 2026, 292 baris (`.work/scratch/verifikasi-M44/eci.csv`; tidak didistribusikan bersama kursus,
unduh ulang untuk Latihan 44.2).

```bash
../../.work/venv/Scripts/python.exe -I code/selisih_eci.py <path>/eci_scores.csv
```

```text
292 model ber-ECI; titik garis depan: tertutup 25, terbuka 24 (seluruh CSV)
Mixtral 8x22B                         119.09 2024-04-17  <- GPT-4 (Mar 2023)           2023-03-14   400 hari = 13.1 bulan
Llama 3-70B                           121.59 2024-04-18  <- GPT-4 (Mar 2023)           2023-03-14   401 hari = 13.2 bulan
Qwen2-72B                             122.73 2024-06-07  <- GPT-4 (Mar 2023)           2023-03-14   451 hari = 14.8 bulan
Llama 3.1-405B                        128.24 2024-07-23  <- GPT-4o (May 2024)          2024-05-13    71 hari = 2.3 bulan
Phi-4                                 129.70 2024-12-12  <- Claude 3.5 Sonnet          2024-06-20   175 hari = 5.7 bulan
DeepSeek-V3                           131.74 2024-12-26  <- o1-mini                    2024-09-12   105 hari = 3.4 bulan
DeepSeek-R1                           138.64 2025-01-20  <- o1                         2024-12-17    34 hari = 1.1 bulan
DeepSeek-R1 (May 2025)                140.85 2025-05-28  <- o1                         2024-12-17   162 hari = 5.3 bulan
Qwen3-235B-A22B-Thinking (Jul 2025)   143.58 2025-07-25  <- Gemini 2.5 Pro (Mar 2025)  2025-03-31   116 hari = 3.8 bulan
DeepSeek-V3.2-Exp                     144.44 2025-09-29  <- o3                         2025-04-16   166 hari = 5.5 bulan
Kimi K2 Thinking                      145.79 2025-11-06  <- o3                         2025-04-16   204 hari = 6.7 bulan
DeepSeek-V3.2                         145.95 2025-12-01  <- o3                         2025-04-16   229 hari = 7.5 bulan
Kimi K2.5                             148.48 2026-01-27  <- GPT-5                      2025-08-07   173 hari = 5.7 bulan
GLM-5.1                               150.35 2026-04-07  <- GPT-5 Pro                  2025-10-07   182 hari = 6.0 bulan
Kimi K2.6                             151.52 2026-04-20  <- Gemini 3 Pro               2025-11-18   153 hari = 5.0 bulan
GLM-5.2                               153.00 2026-06-16  <- GPT-5.2 Pro                2025-12-11   187 hari = 6.1 bulan
Kimi K3                               158.36 2026-07-16  <- GPT-5.4 Pro                2026-03-05   133 hari = 4.4 bulan
DeepSeek V4.1 Flash 1017              158.75 2026-10-17  <- GPT-5.4 Pro                2026-03-05   226 hari = 7.4 bulan
Kimi K3.1 Pro                         161.08 2026-10-23  <- GPT-5.5 Pro                2026-04-23   183 hari = 6.0 bulan
sejak 2025: 13 titik, selisih 1.1-7.5 bulan, median 5.7
teratas: tertutup Claude Opus 5.6 174.7 | terbuka Kimi K3.1 Pro 161.08 | selisih 13.62 poin
exit=0
```

Cocok dengan R44 §2.6 dan sidecar `frontier_terbuka_tertutup` (19 selisih sejak 2024; sejak 2025: 13 titik, 1,1–7,5
bulan, median 5,7).

## 4. Semua hitungan prosa — `[dijalankan]`

```bash
../../.work/venv/Scripts/python.exe -I code/hitung_angka.py
```

```text
== 1. log-perplexity -> perplexity (asumsi nat) dan bit per token
L=0.99 (GPT-3.5          ) PPL=e^L=2.6912  bit/token=1.4283  (bila basis 2: 2^L=1.9862)
L=0.91 (GPT-4            ) PPL=e^L=2.4843  bit/token=1.3129  (bila basis 2: 2^L=1.8790)
L=0.80 (< 0,8            ) PPL=e^L=2.2255  bit/token=1.1542  (bila basis 2: 2^L=1.7411)
L=0.76 (hasil matematika ) PPL=e^L=2.1383  bit/token=1.0964  (bila basis 2: 2^L=1.6935)
L=0.70 (jendela 0,68-0,7 ) PPL=e^L=2.0138  bit/token=1.0099  (bila basis 2: 2^L=1.6245)
penurunan L 0,99->0,76 relatif: 0.2323; penurunan PPL: 1-e^-0,23 = 0.2055

== 2. loss vs AECI
GPT-4o -> o1: dL = +0.000, dAECI = +15.5
o1 -> o3: dL = -0.002, dAECI = +6.5
GPT-4o -> o3: dL = -0.002, dAECI = +22.0
o3 -> GPT-4.5: dL = -0.026, dAECI = -12.0

== 3. rasio parameter aktif, FLOPs forward per token ~ 2*N_aktif
DeepSeek-V4-Pro    aktif/total=3.0625%  2N=9.8e+10  padat seukuran total = 32.65x
DeepSeek-V4-Flash  aktif/total=4.5775%  2N=2.6e+10  padat seukuran total = 21.85x
Kimi K3            aktif/total=3.7143%  2N=2.08e+11  padat seukuran total = 26.92x
gpt-oss-120b       aktif/total=4.3664%  2N=1.02e+10  padat seukuran total = 22.90x
Qwen4-35B-A3B      aktif/total=8.5714%  2N=6e+09  padat seukuran total = 11.67x
expert routed Kimi K3: 16/896 = 1.7857%
expert routed Qwen4-35B-A3B: 8/256 = 3.1250%
expert routed DeepSeek-V4-Pro: 6/384 = 1.5625%

== 4. perkiraan compute 6ND
DeepSeek-V4-Pro    C = 6 x 4.9e+10 x 3.3e+13 = 9.702e+24 FLOPs = 0.0970 x 1e26
DeepSeek-V4-Flash  C = 6 x 1.3e+10 x 3.2e+13 = 2.496e+24 FLOPs = 0.0250 x 1e26
DeepSeek-V3        C = 6 x 3.7e+10 x 1.48e+13 = 3.286e+24 FLOPs = 0.0329 x 1e26
biaya sewa V3 = 2.788e+06 x US$2 = US$5.576 juta
FLOP/s efektif per GPU (cek kewajaran) = 3.274e+14

== 5. harga campuran 3:1 dan rasio harga
gpt-6.3-astra      in 8     out 40    campuran 16  log10 = +1.2041
gpt-6.2-sol        in 2     out 10    campuran 4  log10 = +0.6021
gpt-6.1-terra      in 1     out 5     campuran 2  log10 = +0.3010
gpt-6-luna         in 0.1   out 0.5   campuran 0.2  log10 = -0.6990
claude-fable-5-2   in 8     out 40    campuran 16  log10 = +1.2041
claude-opus-5-6    in 4     out 20    campuran 8  log10 = +0.9031
claude-sonnet-5-6  in 2     out 10    campuran 4  log10 = +0.6021
claude-haiku-5-5   in 0.1   out 0.5   campuran 0.2  log10 = -0.6990
gemini-4-carbon    in 4     out 20    campuran 8  log10 = +0.9031
gemini-4-neon      in 3     out 15    campuran 6  log10 = +0.7782
gemini-helium      in 1.5   out 7.5   campuran 3  log10 = +0.4771
deepseek-v4-pro    in 0.66  out 1.98  campuran 0.99  log10 = -0.0044
deepseek-flash     in 0.15  out 0.6   campuran 0.2625  log10 = -0.5809
rasio harga input gpt-6.3-astra:gpt-6-luna = 80
rasio harga input claude-fable-5-2:claude-haiku-5-5 = 80
rasio harga input gemini-4-carbon:gemini-helium = 2.667
rasio harga input deepseek-v4-pro:deepseek-flash = 4.4
rasio harga input gpt-6.3-astra:claude-opus-5-6 = 2
log10(80) = 1.9031

== 6. peluang menang Arena (text_style_control, 23 Des 2026)
P(Astra > Luna) = 0.6553  (selisih 111.58)
P(Fable 5.2 > Haiku 5.5) = 0.6154  (selisih 81.64)
P(Kimi K3 (Max) > GPT-5.6 Sol (xHigh)) = 0.5036  (selisih 2.47)
P(Terra > Sol) = 0.5132  (selisih 9.20)
P(Carbon > Helium) = 0.5455  (selisih 31.71)

== 7. biaya per tugas vs harga per token (aturan praktis: biaya didominasi output)
rasio biaya per tugas Astra/Luna = 10.65; rasio harga output = 80
rasio token tersirat Luna/Astra = (0.062/0.66) / (0.5/40) = 7.52
GPT-6.3 Astra (max): US$8.71/tugas / US$40 per 1M output = 217,750 token output-setara
Claude Opus 5.6 (max): US$11.54/tugas / US$20 per 1M output = 577,000 token output-setara
rasio Opus/Astra = 2.65

== 8. laju frontier
2025-01-01..2025-12-31: 18 tanggal rilis unik, median jeda 16 hari, jeda [2, 3, 5, 5, 6, 6, 7, 14, 16, 17, 19, 19, 26, 29, 35, 53, 58]
2026-07-01..2026-12-24: 21 tanggal rilis unik, median jeda 6.0 hari, jeda [1, 1, 1, 1, 1, 2, 3, 3, 5, 6, 6, 7, 8, 12, 13, 14, 19, 19, 20, 23]
16/6 = 2.67x lebih rapat
METR: penggandaan 3,61 bulan -> per tahun 2^(12/3,61) = 10.02x (CI 2,08-4,94 -> 5.39x-54.5x)
time horizon GPT-6 Astra p50 2.416 menit = 40.3 jam; CI 792 menit = 13.2 jam s.d. 158.701 menit = 110.2 hari
ECI garis depan tertutup GPT-5 150,00 (2025-08-07) -> Opus 5.6 174,70 (2026-12-21): +24.70 dalam 501 hari
Kimi K3.1 Pro (2026-10-23) vs GPT-5.5 Pro (2026-04-23): 183 hari = 6.0 bulan
ARC-AGI-3 Opus 5.6: Provider Adapter 100,0 - Standard 86,6 = 13.4 poin
exit=0
```

Catatan: perkiraan compute 6·N·D adalah aturan praktis (M16), **bukan** pernyataan DeepSeek; angka ARC Prize dan
Artificial Analysis hanya dikutip (ToS melarang reproduksi) dan tidak dibundel di aset.

## 5. Introspeksi SDK — `[introspeksi]`

SDK vendor tidak dipasang di venv bersama kursus. Keluaran berikut dari venv sekali-pakai riset R44
(`.work/scratch/riset-M44/venv`, dijalankan hanya-baca dengan `-I`): openai 3.76.1, anthropic 2.25.0, google-genai 3.12.0.

```bash
<venv>/Scripts/python.exe -I code/introspeksi_sdk.py
```

```text
openai 3.76.1 | anthropic 2.25.0 | google-genai 3.12.0
OpenAI().responses.create: 39 parameter; wajib []; ada ['reasoning', 'temperature', 'top_p']
Anthropic().messages.create: 23 parameter; wajib ['max_tokens', 'messages', 'model']; ada ['output_config', 'thinking']
genai.Client().models.generate_content: 3 parameter; wajib ['model', 'contents']; ada []
ReasoningEffort: typing.Optional[typing.Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']]
OutputConfigParam.effort: ForwardRef("Optional[Literal['low', 'medium', 'high', 'xhigh', 'max']]", module='anthropic.types.output_config_param')
ThinkingLevel: ['THINKING_LEVEL_UNSPECIFIED', 'MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH']
exit=0
```

## 6. Contoh API tiga vendor — `[tidak dijalankan: butuh kunci API berbayar]`

```bash
../../.work/venv/Scripts/python.exe -I -c "import py_compile; py_compile.compile('code/contoh_api_tiga_vendor.py', doraise=True)"
```

```text
py_compile OK
```

Berkas ini sengaja tidak punya blok `if __name__ == "__main__"` yang memanggil API. ID model (`gpt-6.2-sol`,
`claude-opus-5-6`, `gemini-4-neon`) disalin dari halaman model resmi per 24 Des 2026; cek ulang sebelum dipakai.
