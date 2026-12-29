# M46 · kode pendamping

Semua skrip dijalankan dari folder modul (`modules/m46-llmops-capstone/`) dengan Python venv kursus
(`.work/venv/Scripts/python.exe`, Python 3.12.10). Tidak ada training, tidak ada jaringan, tidak ada API berbayar.
Keluaran di bawah adalah keluaran nyata pada mesin pembuat kursus, 26 Des 2026.

| Berkas | Isi | Tingkat verifikasi | Waktu |
|---|---|---|---|
| `gateway_mini.py` | gateway LLM mini: routing aturan, retry + backoff, fallback, circuit breaker tiga keadaan, token bucket, anggaran, log JSON; penyedia tiruan, jam simulasi | [dijalankan] | ±0,1 dtk |
| `jejak_contoh.py` | jejak satu permintaan RAG + tool: pelacak mini lalu OpenTelemetry SDK 1.46.2 (InMemorySpanExporter), atribut konvensi GenAI, redaksi PII, default tanpa konten | [dijalankan] | ±1 dtk |
| `statistik_gerbang.py` | semua hitungan wajib: ambang/MDE, P(GAGAL) eksak empat aturan + simulasi seed 46, gerbang tiga hasil + n*, gagal palsu menumpuk, ukuran kanari, aturan tiga, anggaran bulanan, estimasi compute capstone | [dijalankan] | ±5–15 dtk |
| `introspeksi_otel.py` | versi paket dan signature OpenTelemetry; cek konstanta `GEN_AI_*` paket semconv lama | [introspeksi] | ±1 dtk |
| `../../../project/tests/test_eval_gate.py` | gerbang tiga hasil sebagai uji pytest pada n-gram Bahasa Mini (berkas milik M46 di `project/`) | [dijalankan] | ±1,5 dtk |

Di Windows, cetak teks non-ASCII dengan `PYTHONIOENCODING=utf-8` (panah `→`, `←`).

## gateway_mini.py

```bash
python code/gateway_mini.py
python code/gateway_mini.py --naif
```

```text
half-open benar (1 percobaan)
[normal] sukses 60/60  fallback 0  p50 0.77 dtk  p95 2.98 dtk  biaya $0.3225
[A mati] sukses 60/60  fallback 18  p50 0.79 dtk  p95 11.00 dtk  biaya $0.4533
[pulih] sukses 60/60  fallback 4  p50 0.81 dtk  p95 2.76 dtk  biaya $0.4665
kejadian breaker: [(148690, 'A-kuat', 'breaker_open'), (189495, 'A-kuat', 'breaker_open'), (228362, 'A-kuat', 'breaker_open'), (268401, 'A-kuat', 'breaker_open')]
contoh log: {"id": 3, "route": "berat", "attempts": [["A-kuat", "timeout", 8000], ["A-kuat", "ok", 2433]], "status": "ok", "provider": "A-kuat", "latency_ms": 10632.936447951943, "cost": 0.01728}
total biaya $1.2423; status: ['ok']
```

```text
half-open naif
[normal] sukses 60/60  fallback 0  p50 0.77 dtk  p95 2.98 dtk  biaya $0.3225
[A mati] sukses 60/60  fallback 18  p50 0.79 dtk  p95 27.40 dtk  biaya $0.4533
[pulih] sukses 60/60  fallback 4  p50 0.81 dtk  p95 2.72 dtk  biaya $0.4665
kejadian breaker: [(148690, 'A-kuat', 'breaker_open'), (206095, 'A-kuat', 'breaker_open'), (261362, 'A-kuat', 'breaker_open'), (317801, 'A-kuat', 'breaker_open')]
total biaya $1.2423; status: ['ok']
```

Angka sama dengan riset R46 §4.1 (p95 2,98 / 11,00 / 2,76 dtk; half-open naif 27,40 dtk; total $1,2423). Fase "pulih"
pada varian naif (2,72 dtk) tidak disebut riset.

## jejak_contoh.py

```bash
PYTHONIOENCODING=utf-8 python code/jejak_contoh.py
```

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

(2) OpenTelemetry: span diekspor 7 | urutan selesai: ['7', '6', '5', '4', '3', '2', '1']
  0001 ← ----  INTERNAL invoke_agent asisten-toko    4530 ms  model=-
  0002 ← 0001  INTERNAL guardrail input                12 ms  model=-
  0003 ← 0001  INTERNAL retrieval                      85 ms  model=-
  0004 ← 0001  CLIENT   chat model-kuat              1700 ms  model=model-kuat
  0005 ← 0001  INTERNAL execute_tool cek_ongkir       230 ms  model=-
  0006 ← 0001  CLIENT   chat model-kuat              2480 ms  model=model-kuat
  0007 ← 0001  INTERNAL guardrail output               15 ms  model=-
  atribut span chat pertama: {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "penyedia-a", "gen_ai.request.model": "model-kuat", "gen_ai.request.max_tokens": 800, "gen_ai.response.time_to_first_chunk": 0.41, "gen_ai.usage.input_tokens": 2350, "gen_ai.usage.output_tokens": 96, "gen_ai.usage.cache_read.input_tokens": 1800, "gen_ai.response.finish_reasons": ["tool_call"]}
  trace_id: 4bf92f3577b34da6a3ce929d0e0e4736 | resource: asisten-toko
```

Dengan opt-in konten (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY`), baris kesepuluh menjadi
`konten dicatat? True | …` dan teks pesan yang dicatat sudah disamarkan (`<email>`, `<telepon>`).
Perbedaan dari skrip riset: atribut buatan aplikasi diberi awalan `app.` (mis. `app.retrieval.indeks`) agar tidak
dikira bagian konvensi; atribut `gen_ai.*` dan seluruh keluaran sama.

## statistik_gerbang.py

```bash
python code/statistik_gerbang.py
```

```text
A. Ambang tertandai dan MDE80 (poin persentase), p = 0,8
     n   ambang_tb  mde80_tb  ambang_b(d=0,10)  mde80_b(d=0,10)
     50     15.68     22.41           8.77           12.53
    100     11.09     15.85           6.20            8.86
    200      7.84     11.21           4.38            6.26
    500      4.96      7.09           2.77            3.96
   1000      3.51      5.01           1.96            2.80
   2000      2.48      3.54           1.39            1.98

B. P(GAGAL) eksak dan simulasi (seed 46, R 1.000), tau 0,02, m 0,03
  n  200 pB 0.8 delta +0.00 d 0.1: eksak 0.4552 / 0.1559 / 0.0260 / 0.7157  sim 443 / 144 / 18 / 715  run1 (151, 9, 11, 29)
  n  200 pB 0.8 delta -0.03 d 0.1: eksak 0.8935 / 0.6299 / 0.2740 / 0.9691  sim 877 / 617 / 269 / 966  run1 (148, 12, 8, 32)
  n  200 pB 0.8 delta -0.05 d 0.1: eksak 0.9863 / 0.8959 / 0.6374 / 0.9970  sim 983 / 886 / 627 / 997  run1 (145, 15, 6, 34)
  n 1000 pB 0.8 delta +0.00 d 0.1: eksak 0.4800 / 0.0202 / 0.0252 / 0.1490  sim 480 / 21 / 29 / 158  run1 (750, 40, 58, 152)
  n 1000 pB 0.8 delta -0.03 d 0.1: eksak 0.9986 / 0.8302 / 0.8593 / 0.9728  sim 999 / 816 / 852 / 968  run1 (738, 52, 42, 168)
  n  500 pB 0.7 delta +0.02 d 0.2: eksak 0.1464 / 0.0200 / 0.0016 / 0.2935  sim 150 / 19 / 0 / 307  run1 (303, 44, 52, 101)

   Kurva OC n 200 (P GAGAL naif / toleransi / ci / noninf):
   delta -0.05: 0.9863 / 0.8959 / 0.6374 / 0.9970
   delta -0.03: 0.8935 / 0.6299 / 0.2740 / 0.9691
   delta -0.01: 0.6313 / 0.2862 / 0.0667 / 0.8424
   delta +0.00: 0.4552 / 0.1559 / 0.0260 / 0.7157
   delta +0.01: 0.2874 / 0.0719 / 0.0086 / 0.5515
   delta +0.02: 0.1554 / 0.0274 / 0.0023 / 0.3738

C. Gerbang tiga hasil (m 0,03): eksak GAGAL / RAGU / LOLOS dan simulasi seed 46
  n  200 delta +0.00: eksak 0.0260 / 0.6897 / 0.2843  sim 18 / 697 / 285
  n  200 delta -0.03: eksak 0.2740 / 0.6951 / 0.0309  sim 269 / 697 / 34
  n 1000 delta +0.00: eksak 0.0252 / 0.1238 / 0.8510  sim 29 / 129 / 842
  n 1000 delta -0.03: eksak 0.8593 / 0.1135 / 0.0272  sim 852 / 116 / 32
  n 2000 delta +0.00: eksak 0.0252 / 0.0000 / 0.9748  sim 30 / 0 / 970
  n 2000 delta -0.03: eksak 0.9903 / 0.0000 / 0.0097  sim 997 / 0 / 3
  n* = 4 z^2 d / m^2 = 1707.3  (d 0,10, m 0,03)

D. Gagal palsu menumpuk 1 - (1 - a)^k
  a 0,05, k 10: 0.4013
  a 0,05, k 20: 0.6415
  a 0,05, k 52: 0.9306
  gerbang naif a = 0.4552, k 20: 0.999995

E. Ukuran kanari (alpha 0,05 satu sisi, power 80%)
  0.005 -> 0.010: sama 3681, 2-sisi 4673, kanari 5% 1711, kanari 1% 1619
  0.010 -> 0.015: sama 6105, 2-sisi 7750, kanari 5% 3005, kanari 1% 2864
  0.020 -> 0.030: sama 3013, 2-sisi 3826, kanari 5% 1485, kanari 1% 1415
  0.010 -> 0.012: sama 33629, 2-sisi 42693, kanari 5% 17210, kanari 1% 16471
  0.050 -> 0.060: sama 6426, 2-sisi 8158, kanari 5% 3293, kanari 1% 3152
  100.000 permintaan/hari, kanari 5%: 1711 permintaan -> 0.34 hari
  100.000 permintaan/hari, kanari 1%: 1619 permintaan -> 1.62 hari
  aturan tiga n 300: 3/n = 0.0100, eksak 1 - 0,05^(1/n) = 0.0099
  aturan tiga n 1000: 3/n = 0.0030, eksak 1 - 0,05^(1/n) = 0.0030

F. Anggaran bulanan: 1 juta permintaan, 3.000 token masuk, 500 keluar (harga daftar 24 Des 2026)
  semua Opus 5.6                     $0.022000/permintaan  $   22,000/bulan
  semua Sonnet 5.6                   $0.011000/permintaan  $   11,000/bulan
  semua Haiku 5.5                    $0.000550/permintaan  $      550/bulan
  routing 70% Haiku, eskalasi 10%    $0.008525/permintaan  $    8,525/bulan
  Opus + cache prefiks 2.000         $0.014400/permintaan  $   14,400/bulan
  routing + cache                    $0.005587/permintaan  $    5,587/bulan
  Opus, batas keluaran 300           $0.018000/permintaan  $   18,000/bulan
  Opus via Batch (-50%)              $0.011000/permintaan  $   11,000/bulan
  hemat routing vs Opus: 61.3%
  cek silang cost.py M45: Opus 0.022000, routing 0.008525, routing + cache 0.005587 -> sama: True

G. Estimasi compute capstone: jam = 6 N D / F
  N   1,874,688 D 4.0e+07 (CPU kursus 52,7 GFLOP/s): 2.37 jam
  N 124,439,808 D 2.5e+09 (1x H100, MFU 0,40): 1.31 jam  biaya $5.62-$6.28
  N 124,439,808 D 2.5e+09 (1x A100, MFU 0,40): 4.15 jam
  N   6,901,760 D 3.0e+07 (CPU kursus 69,9 GFLOP/s): 4.94 jam
  Capstone B CPU: 8.25 dtk/soal -> 200 soal 27.5 menit
  Capstone C SAE GPU: 4.754e+16 FLOP -> 1x A100 MFU 0,30: 8.5 menit
```

Semua angka identik dengan riset R46 §2.3, §2.5, §2.7, §7.2, §7.5 dan sidecar-nya. Bagian F juga dicek silang dengan kalkulator M45 (`project/llm_mini/cost.py` + aset `harga-snapshot`, harga dibaca 24 Des 2026): identik. Satu catatan pembulatan: hemat
routing tepatnya 61,25%; Python mencetak 61,3% (nilai float sedikit di atas 0,6125), riset menulis 61,2%. Halaman memakai 61,25%.

## introspeksi_otel.py

```bash
python code/introspeksi_otel.py
```

```text
opentelemetry-api 1.46.2
opentelemetry-sdk 1.46.2
opentelemetry-semantic-conventions 0.67b2
TracerProvider(self, sampler: sdk.trace.sampling.Sampler | None = None, resource: sdk.resources.Resource | None = None, shutdown_on_exit: bool = True, active_span_p…
Tracer.start_span(self, name: str, context: context.context.Context | None = None, kind: trace.SpanKind = <SpanKind.INTERNAL: 0>, attributes: Mapping[str, str | bool |…
InMemorySpanExporter(self, max_spans: int | None = None) -> None
SimpleSpanProcessor(self, span_exporter: 'SpanExporter', *, meter_provider: 'MeterProvider | None' = None)
trace.set_span_in_context(span: trace.span.Span, context: context.context.Context | None = None) -> context.context.Context
Resource.create(attributes: Mapping[str, str | bool | int | float | bytes | Sequence['AnyValue'] | Mapping[str, 'AnyValue'] | None] | None = None, schema_url: str | …
konstanta GEN_AI_* di paket semconv: 60
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = gen_ai.usage.cache_creation.input_tokens
ada GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS? False
```

## project/tests/test_eval_gate.py

```bash
cd ../../project
python -m pytest -v tests/test_eval_gate.py
```

```text
collecting ... collected 20 items

tests/test_eval_gate.py::test_arah_selisih_paired_diff PASSED            [  5%]
tests/test_eval_gate.py::test_identik_lolos PASSED                       [ 10%]
tests/test_eval_gate.py::test_bug_pemotongan_gagal PASSED                [ 15%]
tests/test_eval_gate.py::test_unigram_ragu_bukan_setara PASSED           [ 20%]
tests/test_eval_gate.py::test_bigram_gagal PASSED                        [ 25%]
tests/test_eval_gate.py::test_seri_harus_dihitung_salah PASSED           [ 30%]
tests/test_eval_gate.py::test_gate3_sama_dengan_hitungan PASSED          [ 35%]
tests/test_eval_gate.py::test_vektor_keputusan[200-0-0-LOLOS] PASSED     [ 40%]
tests/test_eval_gate.py::test_vektor_keputusan[200-12-8-RAGU] PASSED     [ 45%]
tests/test_eval_gate.py::test_vektor_keputusan[200-15-6-GAGAL] PASSED    [ 50%]
tests/test_eval_gate.py::test_vektor_keputusan[1000-52-42-LOLOS] PASSED  [ 55%]
tests/test_eval_gate.py::test_vektor_keputusan[1000-60-30-GAGAL] PASSED  [ 60%]
tests/test_eval_gate.py::test_vektor_keputusan[78-21-21-RAGU] PASSED     [ 65%]
tests/test_eval_gate.py::test_vektor_keputusan[1000-40-58-LOLOS] PASSED  [ 70%]
tests/test_eval_gate.py::test_vektor_keputusan[78-7-0-GAGAL] PASSED      [ 75%]
tests/test_eval_gate.py::test_vektor_keputusan[78-0-2-LOLOS] PASSED      [ 80%]
tests/test_eval_gate.py::test_vektor_keputusan[500-44-52-LOLOS] PASSED   [ 85%]
tests/test_eval_gate.py::test_vektor_keputusan[2000-110-90-LOLOS] PASSED [ 90%]
tests/test_eval_gate.py::test_n_kurang_dari_dua_ditolak PASSED           [ 95%]
tests/test_eval_gate.py::test_gagal_palsu_terkendali PASSED              [100%]

============================= 20 passed in 1.39s ==============================
```

Angka acuan model mini (78 soal, n-gram add-k 0,01, `corpus(20000, 1)`, seri dihitung salah): dasar 3-gram 31/78;
3-gram korpus seed 3 33/78 (b 0, c 2, LOLOS); 2-gram 24/78 (b 7, c 0, GAGAL); 1-gram 31/78 (b 21, c 21, RAGU);
3-gram 500 kalimat 33/78 (b 3, c 5, RAGU); 3-gram "bug pemotongan" 15/78 (b 26, c 10, GAGAL). Semuanya sama dengan
prototipe riset R46 §2.3.

**Temuan builder (seri):** model "bug pemotongan" punya 47 soal seri dari 78. Bila seri dimenangkan indeks 0
(argmax biasa; di soal Bahasa Mini jawaban benar selalu indeks 0), model itu tampak 58/78 dan lolos gerbang
(CI selisih [+0,2132; +0,4791]). `llm_mini.eval.mc_accuracy` (M40) memakai argmax biasa, jadi uji ini memakai
penilai sendiri `skor_per_soal` yang menghitung seri sebagai salah, plus uji `test_seri_harus_dihitung_salah`.
