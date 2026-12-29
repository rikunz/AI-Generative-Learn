# M40 · Evaluasi LLM — kode pendamping

Semua skrip dijalankan dari folder `modules/m40-evaluasi/` dengan Python venv kursus (3.12, CPU):

```bash
cd modules/m40-evaluasi
../../.work/venv/Scripts/python.exe -I code/<skrip>.py
```

Flag `-I` mengabaikan variabel lingkungan Python pengguna; skrip memanggil `sys.stdout.reconfigure(encoding="utf-8")`
sendiri karena keluarannya memuat θ, ±, dan →. Waktu di bawah diukur di satu mesin (i7-12700H, tanpa GPU) dengan beban
paralel dari agent lain, jadi anggap sebagai rentang. Keluaran di bawah adalah keluaran nyata yang juga ditempel di
halaman modul (26 Des 2026).

| Berkas | Isi | Tingkat verifikasi | Waktu |
|---|---|---|---|
| `statistik_eval.py` | galat baku, Wald vs Wilson, uji tak berpasangan vs berpasangan, McNemar, ukuran sampel, MDE, simulasi cakupan dan korelasi, banyak perbandingan, pass@k | [dijalankan] | ±2 dtk |
| `bradley_terry.py` | Bradley–Terry (MM), SE Fisher, bootstrap, Elo online, simulasi suara mulberry32 (vektor uji `lab-arena`) | [dijalankan] | ±1–8 dtk |
| `bias_juri.py` | model juri bias: rumus analitik + Monte Carlo (vektor uji `lab-bias-juri`) | [dijalankan] | < 1 dtk |
| `eval_bahasa_mini.py` | `project/llm_mini/eval.py` pada Bahasa Mini v1: perplexity, pilihan ganda via logprob, uji berpasangan, `evaluate()` | [dijalankan] | ±1–2 dtk |
| `harness_contoh.py` + `harness/` | lm-eval 0.4.13 `simple_evaluate` pada SmolLM2-135M, 20 soal Indonesia, dua template | [dijalankan] | 155–175 dtk total pada dua run (termasuk antre slot torch dan memuat model); `simple_evaluate` ±13 dtk |
| `introspeksi_harness.py` | signature kartu fungsi: lm-eval, scipy, numpy, stdlib; inspect-ai dan arena-rank dibaca statis | [introspeksi] | ±4 dtk |
| `buat_aset.py` | pembuat aset `benchmark-data` dan `leaderboard-snapshot` (milik M40) | [dijalankan] | < 1 dtk |
| `test_eval.py` | uji pytest `project/llm_mini/eval.py`: vektor riset + smoke GPT mini berbobot ACAK | [dijalankan] + [smoke] | < 10 dtk |

Tidak ada training. GPT mini di `test_eval.py` berbobot acak (tidak dilatih) dan hanya membuktikan adaptor
`gpt_logprob_fn` berjalan (perplexity ≈ ukuran vocabulary). Uji ini bisa disalin orchestrator ke
`project/tests/test_eval.py` (pola M27/M28).

## statistik_eval.py [dijalankan]

```text
== A. galat baku dan CI 95% pada p = 0,70
 n=  100  SE 0.045826  Wald [0.6102, 0.7898] (±8.98 poin)  Wilson [0.6042, 0.7811]
 n=  500  SE 0.020494  Wald [0.6598, 0.7402] (±4.02 poin)  Wilson [0.6584, 0.7385]
 n= 2000  SE 0.010247  Wald [0.6799, 0.7201] (±2.01 poin)  Wilson [0.6795, 0.7197]
 p=0,5 (terlebar): n=  100  ±9.80 poin
 p=0,5 (terlebar): n=  500  ±4.38 poin
 p=0,5 (terlebar): n= 2000  ±2.19 poin
 GPQA Diamond n=198 p=0,968: SE 0.0125  ±2.45 poin
 n kecil (20 soal, 5 benar = 25%): Wald [0.060, 0.440]  Wilson [0.112, 0.469]  stderr lm-eval 0.0993
== B. simulasi cakupan (berapa persen interval 95% memuat p sebenarnya)
 Wald n=100 p=0,7: 0.9514
 n=20 p=0,9: Wald 0.8756 vs Wilson 0.9576
== C. pertanyaan pemandu: A 71,2 vs B 70,4
 n=500: SE_A 0.02025 SE_B 0.02041 SE_selisih 0.02876 z 0.278 p 0.781 CI [-4.84; +6.44] poin
 n=2000: SE_A 0.01013 SE_B 0.01021 SE_selisih 0.01438 z 0.556 p 0.578 CI [-2.02; +3.62] poin
 n=500 berpasangan rho=0.0: SE 0.028756 z 0.278 p 0.781 CI [-4.84; +6.44] poin
 n=500 berpasangan rho=0.5: SE 0.020334 z 0.393 p 0.694 CI [-3.19; +4.79] poin
 n=500 berpasangan rho=0.8: SE 0.012861 z 0.622 p 0.534 CI [-1.72; +3.32] poin
 ambang selisih n=500: cek tumpang-tindih 1,96(SE_A+SE_B) = 7.97 poin | tak berpasangan 5.64 | berpasangan rho 0,5 3.99
== D. berpasangan dari hitungan diskordan + McNemar eksak
 n=  500 b= 22 c= 18: selisih 0.0080 SE 0.01266 CI [-0.0168; +0.0328] p normal 0.527 McNemar 0.636
 n= 2000 b= 88 c= 72: selisih 0.0080 SE 0.00632 CI [-0.0044; +0.0204] p normal 0.206 McNemar 0.236
 n= 2000 b= 60 c= 44: selisih 0.0080 SE 0.00510 CI [-0.0020; +0.0180] p normal 0.117 McNemar 0.141
 n=10000 b=440 c=360: selisih 0.0080 SE 0.00283 CI [+0.0025; +0.0135] p normal 0.005 McNemar 0.005
 n= 2000 b= 15 c=  5: selisih 0.0050 SE 0.00223 CI [+0.0006; +0.0094] p normal 0.025 McNemar 0.041
== E. simulasi dua model yang berbagi 'kemudahan' soal (n = 500, 4.000 ulangan)
 SD empiris selisih 0.02463 | rata-rata SE berpasangan 0.02437 | rata-rata SE tak berpasangan 0.02938
== F. ukuran sampel untuk selisih 1 poin (alfa 0,05 dua sisi, power 0,80)
 (z_0,025 + z_0,20)^2 = 7.8489
 delta 1 poin: tak berpasangan 32644 | rho 0,3 22851 | rho 0,5 16323 | rho 0,7 9795
 delta 2 poin: tak berpasangan 8077 | rho 0,3 5655 | rho 0,5 4040 | rho 0,7 2425
 delta 5 poin: tak berpasangan 1248 | rho 0,3 875 | rho 0,5 625 | rho 0,7 376
 cek contoh Miller (varians 1/9, delta 0,03): 969.0
 MDE n=  200: tak berpasangan 12.84 poin | berpasangan rho 0,5 9.08 poin
 MDE n=  500: tak berpasangan 8.12 poin | berpasangan rho 0,5 5.74 poin
 MDE n= 2000: tak berpasangan 4.06 poin | berpasangan rho 0,5 2.87 poin
 MDE n=10000: tak berpasangan 1.82 poin | berpasangan rho 0,5 1.28 poin
== G. banyak perbandingan dan resampling
 m= 1: peluang minimal satu positif palsu 1-0,95^m = 0.050 | Bonferroni alfa/m = 0.0500
 m= 5: peluang minimal satu positif palsu 1-0,95^m = 0.226 | Bonferroni alfa/m = 0.0100
 m=10: peluang minimal satu positif palsu 1-0,95^m = 0.401 | Bonferroni alfa/m = 0.0050
 m=20: peluang minimal satu positif palsu 1-0,95^m = 0.642 | Bonferroni alfa/m = 0.0025
 resampling K= 1: Var relatif (1 + 2/K)/3 = 1.000
 resampling K= 2: Var relatif (1 + 2/K)/3 = 0.667
 resampling K= 4: Var relatif (1 + 2/K)/3 = 0.500
 resampling K=16: Var relatif (1 + 2/K)/3 = 0.375
== H. pass@k (penaksir tak bias Chen dkk. 2021)
 n=10 c=3 k=1: 1 - C(7,1)/C(10,1) = 0.3000
 n=10 c=3 k=5: 1 - C(7,5)/C(10,5) = 0.9167
 n=10 c=3 k=10: 1 - C(7,10)/C(10,10) = 1.0000
```

## bradley_terry.py [dijalankan]

```text
== 1. tiga model: θ = (A 0,8; B 0,5; C 0)
 P(A > B) = 0.5744
 P(A > C) = 0.6900
 P(B > C) = 0.6225
 skala Elo per satuan θ: 173.7178 | Elo (C = 1000): A 1138.97, B 1086.86
  selisih Elo  10 → peluang menang 0.5144
  selisih Elo  20 → peluang menang 0.5288
  selisih Elo  30 → peluang menang 0.5431
  selisih Elo  50 → peluang menang 0.5715
  selisih Elo 100 → peluang menang 0.6401
  selisih Elo 200 → peluang menang 0.7597
  selisih Elo 400 → peluang menang 0.9091
== 2. MLE dari hitungan menang A–B 60–40, A–C 70–30, B–C 62–38
 θ MLE (C = 0): [0.8646, 0.4742, 0.0] | Elo: [1150.2, 1082.4, 1000.0]
  A vs B: empiris 0.600 | model 0.596
  A vs C: empiris 0.700 | model 0.704
  B vs C: empiris 0.620 | model 0.616
  menang diamati [130, 102, 68] | menang diprediksi [130.0, 102.0, 68.0] (sama di titik MLE)
 SE Fisher (C jangkar): A 0.1747, B 0.1695 → ±59.5 dan ±57.7 Elo
 Elo online K=32 urutan per pasangan: [738.0, 939.0, 1323.0] | dibalik: [1442.5, 948.8, 608.7]
== 3. lab-arena: θ tersembunyi [1,0; 0,9; 0,8; 0,4; 0,0], suara mulberry32
 mulberry32(42) tiga uniform pertama: [0.6011037519, 0.448290559, 0.8524657935]
 N=  200 b_pos=0.0: menang [45, 47, 50, 37, 21] | θ [0.4924, 0.2892, 0.237, -0.2847, -0.7338] | Elo(E=1000) [1213.0, 1177.7, 1168.7, 1078.0, 1000.0]
    bootstrap B=100 (seed 43): CI θ [(0.1404, 0.9809), (-0.1596, 0.7535), (-0.1308, 0.6589), (-0.7599, 0.0106), (-1.2233, -0.3417)]
    CI peringkat [(1, 3), (1, 4), (1, 3), (3, 5), (4, 5)]
 N= 2000 b_pos=0.0: menang [480, 476, 447, 341, 256] | θ [0.3814, 0.2828, 0.2488, -0.2699, -0.643] | Elo(E=1000) [1178.0, 1160.8, 1154.9, 1064.8, 1000.0]
    bootstrap B=100 (seed 43): CI θ [(0.2749, 0.5161), (0.1692, 0.3921), (0.137, 0.3395), (-0.3754, -0.1465), (-0.734, -0.5297)]
    CI peringkat [(1, 2), (1, 3), (1, 3), (4, 4), (5, 5)]
 N=20000 b_pos=0.0: menang [4969, 4640, 4442, 3438, 2511] | θ [0.4071, 0.2896, 0.1811, -0.2416, -0.6362] | Elo(E=1000) [1181.2, 1160.8, 1142.0, 1068.5, 1000.0]
 N= 2000 b_pos=0.8: menang [465, 462, 435, 364, 274] | θ [0.3116, 0.2216, 0.1936, -0.1709, -0.5559] | Elo(E=1000) [1150.7, 1135.1, 1130.2, 1066.9, 1000.0]
    bootstrap B=100 (seed 43): CI θ [(0.1813, 0.4404), (0.1127, 0.3271), (0.0833, 0.3137), (-0.2709, -0.0524), (-0.6629, -0.4524)]
    CI peringkat [(1, 3), (1, 3), (1, 3), (4, 4), (5, 5)]
 Elo online K=4 urutan simulasi: [1023.2, 1045.8, 1077.4, 975.0, 878.6]
 Elo online K=4 urutan dibalik:  [1091.7, 1052.3, 1038.1, 944.4, 873.6]
```

## bias_juri.py [dijalankan]

```text
q    s    b_pos b_diri | acak   X_pertama tukar  | panel
0.5  2    1     0      | 0.5000 0.6108    0.5000 | 0.5000
0.5  2    1     0.5    | 0.5604 0.6741    0.5604 | 0.5000
0.5  2    0     0.5    | 0.5533 0.5533    0.5533 | 0.5000
0.6  2    1     0      | 0.5684 0.6791    0.5684 | 0.5866
0.6  2    1     1.0    | 0.6827 0.7892    0.6827 | 0.5851
acuan juri tanpa bias: q 0,5 → 0.5000; q 0,6 → 0.5762; akurasi juri σ(s=2) = 0.8808
MC acak (q 0,5, s 2, b_pos 1, b_diri 0,5, M 20.000, seed 7) = 0.5594 (analitik 0.5604)
MC acak M 1.000, seed 7 = 0.5360
```

## eval_bahasa_mini.py [dijalankan]

```text
Bahasa Mini v1: 88 token | latih 142615 token | uji 14229 token | lantai eksak exp(H) = 2.921149 | 78 soal

== 1. perplexity: aliran (format training) vs per kalimat dengan riwayat </s>×(n−1)
 2-gram  aliran 4.5762   per kalimat 4.5762
 3-gram  aliran 3.5888   per kalimat 4.7509
 4-gram  aliran 3.6296   per kalimat 6.9374
 oracle  2.9276 (kalimat independen: konteks tidak berpengaruh)

== 2. akurasi pilihan ganda lewat logprob (argmax Σ log p kalimat penuh)
 2-gram  24/78 = 0.3077  Wilson95 [0.2163; 0.4171]  {'dunia-hewan': '2/6', 'dunia-warna': '3/6', 'dunia-tempat': '5/6', 'salin': '5/30', 'aturan': '9/30'}
 3-gram  31/78 = 0.3974  Wilson95 [0.2961; 0.5084]  {'dunia-hewan': '6/6', 'dunia-warna': '6/6', 'dunia-tempat': '5/6', 'salin': '5/30', 'aturan': '9/30'}
 4-gram  29/78 = 0.3718  Wilson95 [0.2729; 0.4827]  {'dunia-hewan': '6/6', 'dunia-warna': '6/6', 'dunia-tempat': '6/6', 'salin': '5/30', 'aturan': '6/30'}
 oracle  78/78 = 1.0000  Wilson95 [0.9531; 1.0000]  {'dunia-hewan': '6/6', 'dunia-warna': '6/6', 'dunia-tempat': '6/6', 'salin': '30/30', 'aturan': '30/30'}

== 3. perbandingan berpasangan pada soal yang sama
 3-gram vs 2-gram: 3-gram-saja 7, 2-gram-saja 0, selisih +9.0 poin, CI95 [+2.6; +15.4], McNemar eksak p = 0.0156
 4-gram vs 3-gram: 4-gram-saja 6, 3-gram-saja 8, selisih -2.6 poin, CI95 [-12.0; +6.9], McNemar eksak p = 0.7905

== 4. evaluate(): kartu hasil satu model (3-gram)
 ppl_uji 3.5888 (14229 token)
 pg_78 acc 0.3974 = 31/78 | Wilson (0.2961, 0.5084) | Wald (0.2888, 0.506) | stderr 0.0558 | bootstrap (0.2949, 0.5128) | ECE 0.2118
detik 1.4
```

Catatan: pada format aliran (sama dengan training, tanpa `<s>` di dalam aliran) perplexity 3-gram 3,5888 dan 4-gram
3,6296. Angka 4,7509 dan 6,9374 di catatan riset R40 §4.7 muncul bila setiap kalimat dinilai dengan riwayat
`</s>×(n−1)`, konteks yang tidak pernah muncul di aliran training; halaman memakai keduanya sebagai contoh detail harness.
Akurasi pilihan ganda tidak terpengaruh, karena dua token pertama semua opsi sama.

Demo modul proyek (`cd project && ../.work/venv/Scripts/python.exe -m llm_mini.eval`):

```text
token uji 14229 | lantai eksak (exp entropy rate) 2.921149 | PPL uniform 88
PPL aliran: 2-gram 4.5762 | 3-gram 3.5888 | 4-gram 3.6296 | oracle 2.9276
2-gram: 24/78 = 0.3077 Wilson95 (0.2163, 0.4171)
3-gram: 31/78 = 0.3974 Wilson95 (0.2961, 0.5084)
4-gram: 29/78 = 0.3718 Wilson95 (0.2729, 0.4827)
oracle: 78/78 = 1.0000 Wilson95 (0.9531, 1.0000)
berpasangan 4-gram vs 3-gram: 4-saja 6, 3-saja 8, selisih -0.0256 CI (-0.1201, +0.0688), McNemar eksak p = 0.7905
evaluate(3-gram): acc 0.3974 stderr 0.0558 bootstrap95 (0.2949, 0.5128) ECE 0.2118 | per kategori {'dunia-hewan': (6, 6), 'dunia-warna': (6, 6), 'dunia-tempat': (5, 6), 'salin': (5, 30), 'aturan': (9, 30)}
sample_size(0.70, 0.01) = 32644 | rho 0,5 = 16323 | MDE n=500 8.12 poin
detik 1.2
```

## harness_contoh.py [dijalankan]

Butuh `HuggingFaceTB/SmolLM2-135M` di cache kursus (`.work/cache/hf`, revisi 93efa2f097d58c2a74874c7e644dbc9b0cee75a2);
skrip memasang `HF_HUB_OFFLINE=1`. Peringatan `fatal: not a git repository` dari lm-eval tidak berbahaya.
Soal pertama di `harness/soal_mini.jsonl` diubah builder dari "Ibu kota Indonesia sejak 1945 adalah" (ambigu: Yogyakarta
menjadi ibu kota 1946–1949) menjadi "Ibu kota Indonesia pada tahun 2000 adalah"; hasilnya identik dengan riset.

```text
detik simple_evaluate: 12.6
tipe hasil: dict | kunci: ['config', 'configs', 'date', 'eot_token_id', 'git_hash', 'group_subtasks', 'higher_is_better', 'lm_eval_version', 'max_length', 'n-samples', 'n-shot', 'pretty_env_info', 'results', 'samples', 'tokenizer_bos_token', 'tokenizer_eos_token', 'tokenizer_pad_token', 'transformers_version', 'upper_git_hash', 'versions']
mini_id_mc_a {'name': 'mini_id_mc_a', 'alias': 'mini_id_mc_a', 'sample_len': 20, 'acc,none': 0.25, 'acc_stderr,none': 0.0993, 'acc_norm,none': 0.2, 'acc_norm_stderr,none': 0.0918}
mini_id_mc_b {'name': 'mini_id_mc_b', 'alias': 'mini_id_mc_b', 'sample_len': 20, 'acc,none': 0.2, 'acc_stderr,none': 0.0918, 'acc_norm,none': 0.2, 'acc_norm_stderr,none': 0.0918}
kunci satu sampel: ['acc', 'acc_norm', 'arguments', 'doc', 'doc_hash', 'doc_id', 'filter', 'filtered_resps', 'metrics', 'prompt_hash', 'resps', 'target', 'target_hash']
per_item A: [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
per_item B: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1]
A 5/20 Wilson95 [0.112; 0.469] | stderr gaya lm-eval 0.0993
A − B = +0.05 (A-saja 2, B-saja 1), SE berpasangan 0.0881, CI95 [-0.123; +0.223], McNemar eksak p = 1.000
hash prompt soal 0: c3c5926406ea6b90 vs 281ff4484915efe8
```

## introspeksi_harness.py [introspeksi]

inspect-ai 0.3.298 tidak dipasang (dry-run `uv` menurunkan boto3/botocore/fsspec di venv bersama); arena-rank 0.1.1 tidak
dipasang (mem-pin numpy==2.3.3 dan jax==0.8.1). Keduanya dibaca statis dengan `ast` dari sdist/wheel resmi PyPI (wheel
arena-rank: sha256 e0f64e3c01a9bc141a6bd22d6548d49064ed3688286f826ce24d85a3b3dad3ce, sama dengan metadata PyPI).

```text
versi: {'lm-eval': '0.4.13', 'scipy': '1.18.1', 'numpy': '2.5.5', 'torch': '2.16.0'} | Python 3.12.10
lm_eval.simple_evaluate (model: 'str | LM', model_args: 'str | dict[str, str | int | float] | None' = None, tasks: 'list[str | dict[str, Any] | Task] | None' = None, num_fewshot: 'int | None' = None, batch_size: 'int | str | None' = None, max_batch_size: 'int | None' = None, device: 'str | None' = None, use_cache: 'str | None' = None, cache_requests: 'bool' = False, rewrite_requests_cache: 'bool' = False, delete_requests_cache: 'bool' = False, limit: 'int | float | None' = None, samples: 'dict[str, list[int]] | None' = None, bootstrap_iters: 'int' = 100000, check_integrity: 'bool' = False, write_out: 'bool' = False, log_samples: 'bool' = True, evaluation_tracker: 'EvaluationTracker | None' = None, system_instruction: 'str | None' = None, apply_chat_template: 'bool | str' = False, fewshot_as_multiturn: 'bool' = True, gen_kwargs: 'str | dict[str, str | float | int] | None' = None, task_manager: 'TaskManager | None' = None, verbosity=None, predict_only: 'bool' = False, random_seed: 'int' = 0, numpy_random_seed: 'int' = 1234, torch_random_seed: 'int' = 1234, fewshot_random_seed: 'int' = 1234, confirm_run_unsafe_code: 'bool' = False, metadata: 'dict[str, Any] | None' = None) -> 'EvalResults | None'
lm_eval.tasks.TaskManager (self, verbosity: 'str | None' = None, include_path: 'str | Path | list[str | Path] | None' = None, include_defaults: 'bool' = True, metadata: 'dict[str, dict[str, Any] | str] | None' = None) -> 'None'
scipy.stats.binomtest (k, n, p=0.5, alternative='two-sided')
scipy.stats.norm.ppf (q, *args, **kwds)
statistics.NormalDist (mu=0.0, sigma=1.0)
statistics.NormalDist.inv_cdf (self, p)
math.comb (n, k, /)
numpy.std (a, axis=None, dtype=None, out=None, ddof=0, keepdims=<no value>, *, where=<no value>, mean=<no value>, correction=<no value>)
binomtest(8, 14).pvalue = 0.7905 | tipe: BinomTestResult
inspect_ai.eval (statis, 65 parameter + **kwargs): ['tasks', 'model', 'model_args', 'task_args', 'sandbox', 'solver', 'log_dir', 'limit', 'epochs', 'message_limit', 'token_limit', 'time_limit', 'cost_limit', 'model_cost_config', 'score'] → list[EvalLog]
arena_rank BradleyTerry.__init__(self, n_competitors, scale: float=400.0, base: float=10.0, init_rating: float=1000.0, hessian_reg: float=1e-05, max_iter: int=1000, ftol: float=1e-09, gtol: float=1e-09, dtype=jnp.float64, verbose: bool=False)
arena_rank BradleyTerry.compute_ratings_and_cis(self, dataset: PairDataset, significance_level: float=0.05, ci_method: str='sandwich', num_bootstrap: int=100, seed: int=42, n_jobs: int=-1) -> Dict[str, Any]
arena_rank PairDataset.from_pandas(df, competitor_cols: list=['model_a', 'model_b'], outcome_col: str='winner', outcome_map: Callable[[str], float]=default_outcome_map, reweighted: bool=False, min_pair_count: int=50) -> 'PairDataset'
```

## buat_aset.py [dijalankan]

Menulis `assets/models/benchmark-data.js` dan `assets/models/leaderboard-snapshot.js` (lisensi dan sumber di berkas
`.NOTICE.md` masing-masing). Seri ARC-AGI-1, ARC-AGI-2, dan HLE tidak dibundel: di data Epoch ketiganya berasal dari
berkas `*_external.csv` (papan ARC Prize, yang melarang reproduksi; HLE tanpa keterangan sumber/lisensi).

```text
benchmark-data.js 13.6 kB | 9 seri, 156 titik, 13 sumber | dikecualikan: ARC-AGI-1, ARC-AGI-2, HLE
umur ke ambang (tahun) | 50% / 80% / 90% | cek vs sidecar umur_benchmark:
  HellaSwag                          rilis 2019-05-19 | [2.21, 3.53, 3.82] | teratas 0.9530 (norm 0.9373) | cocok
  MMLU                               rilis 2020-09-07 | [1.52, 2.51, None] | teratas 0.8810 (norm 0.8413) | cocok
  MATH level 5                       rilis 2021-03-05 | [3.19, 3.52, 3.79] | teratas 0.9813 (norm 0.9813) | cocok
  GSM8K                              rilis 2021-10-27 | [0.38, 1.38, 1.38] | teratas 0.9450 (norm 0.9450) | cocok
  GPQA Diamond                       rilis 2023-11-20 | [0.81, 1.34, 2.0] | teratas 0.9684 (norm 0.9978) | cocok
  SWE-bench Verified                 rilis 2024-08-13 | [0.53, 1.67, None] | teratas 0.8347 (norm 0.8347) | cocok
  OTIS Mock AIME                     rilis 2024-12-19 | [0.0, 0.32, 0.63] | teratas 1.0000 (norm 1.0000) | cocok
  FrontierMath (versi 2025-02-28)    rilis 2025-02-28 | [0.42, 1.01, 1.15] | teratas 0.5240 (norm 0.9193) | -
  FrontierMath Tier 1–3 v2           rilis 2026-06-12 | [0.0, 0.0, 0.0] | teratas 0.9509 (norm 1.0009) | cocok
GPQA Diamond: ambang 80% = 0.826 → ('2025-03-25', 0.8384, 'gemini-2.5-pro-exp-03-25', 1.34)

leaderboard-snapshot.js 58.4 kB | ECI 292 model (2023-02-24 … 2026-12-21), snapshot 22, berharga 13 | Arena 25 baris
garis depan Pareto (ECI maks, harga campuran min): Claude Haiku 5.5 (160.05; $0.2); GPT-6.1 Terra (167.52; $2); GPT-6.2 Sol (169.33; $4); Gemini 4 Neon (170.89; $6); Claude Opus 5.6 (174.70; $8)
  didominasi: DeepSeek V4 Pro 0813 (155.68; $0.99) oleh Claude Haiku 5.5 (160.05; $0.2)
  didominasi: GPT-6 Luna (156.86; $0.2) oleh Claude Haiku 5.5 (160.05; $0.2)
  didominasi: DeepSeek V4.1 Flash 1017 (158.75; $0.2625) oleh Claude Haiku 5.5 (160.05; $0.2)
  didominasi: Claude Fable 5.2 (172.09; $16) oleh Claude Opus 5.6 (174.70; $8)
  didominasi: Gemini 4 Carbon (169.61; $8) oleh Claude Opus 5.6 (174.70; $8)
  didominasi: GPT-6.3 Astra (174.66; $16) oleh Claude Opus 5.6 (174.70; $8)
  didominasi: Gemini Helium (166.72; $3) oleh GPT-6.1 Terra (167.52; $2)
  didominasi: Claude Sonnet 5.6 (168.94; $4) oleh GPT-6.2 Sol (169.33; $4)
rank UB dihitung ulang dari CI = kolom dataset: True [1, 2, 2, 2, 4, 4, 5, 6, 6, 6, 6, 6]
Arena #1 GPT-6.3 Astra (Max) 1552.14 [1542.18; 1562.1] ±9.96 (5305 suara)
jangkar skala ECI (tanpa CI): Claude 3.5 Sonnet = 130 (2024-06-20); GPT-5 = 150 (2025-08-07)
```

## test_eval.py [dijalankan] + [smoke]

```bash
.work/venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -s modules/m40-evaluasi/code/test_eval.py   # dari root proyek
```

```text
......PPL GPT mini acak = 88.65 (V = 88)
akurasi pilihan ganda GPT acak = 0.1410
.
7 passed in 5.60s
```
