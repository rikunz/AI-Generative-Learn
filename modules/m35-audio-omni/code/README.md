# Kode pendamping M35 — Audio, Speech & Model Omni Real-time

Semua skrip dijalankan di mesin pembuat kursus (Windows 11, Python 3.12, CPU, tanpa GPU) pada 26 Des 2026, dari folder
modul `modules/m35-audio-omni/`. Keluaran di bawah disalin dari terminal apa adanya; angka yang sama dipakai di halaman
modul dan di selftest lab (`VAI.m35.selftest()`, 157 baris). Label tingkat verifikasi mengikuti `_swarm/CURRICULUM.md` §5.
Tidak ada training di modul ini. Waktu jalan adalah satu mesin dengan beban paralel (beberapa agent lain berjalan bersamaan).

| Berkas | Label | Isi |
|---|---|---|
| `hitung_token_audio.py` | [dijalankan] | laju frame, token/detik, bitrate, token durasi, token teks pembanding, biaya OpenAI Realtime (dengan/tanpa cache ideal), pembanding per menit; `--latihan` = kunci Latihan 35.1 |
| `rvq_dari_nol.py` | [dijalankan] | RVQ dengan k-means dari nol, data dari `Rng` kursus; kurva MSE untuk k = 2/4/8/16; VQ penuh vs RVQ; kasus kode mati |
| `lab_vectors.py` | [dijalankan] | acuan Python untuk lab latensi, Thinker–Talker, dan full-duplex (vektor uji selftest) |
| `introspeksi_codec.py` | [dijalankan] (bobot acak, hanya shape) | `MimiModel`/`EncodecModel` dari config default transformers 5.27.1: shape kode untuk 1/2/10 detik |
| `buat_aset_tabel_omni.py` | [dijalankan] | mengemas sidecar R35 `tabel_omni` menjadi `assets/models/tabel-omni.js` |
| `realtime_contoh.py` | [tidak dijalankan: butuh kunci API OpenAI berbayar dan internet] | klien WebSocket satu giliran suara; event dari dokumentasi resmi (24 Des 2026) |

Python: `..\..\.work\venv\Scripts\python.exe` (venv kursus: numpy 2.5.5, torch 2.16.0+cpu, transformers 5.27.1).
Berkas `project/` tidak disentuh: spesifikasi M35 tidak memiliki berkas proyek (`meta.project` kosong).

## 1. `hitung_token_audio.py` [dijalankan, < 1 detik]

```bash
cd modules/m35-audio-omni
..\..\.work\venv\Scripts\python.exe code\hitung_token_audio.py
```

```text
SoundStream 6 kbps       f=  75.0000 Hz  token/s=  600.00  bitrate=  6000.00 bps  10 menit= 360000 token
EnCodec 24 kHz 6 kbps    f=  75.0000 Hz  token/s=  600.00  bitrate=  6000.00 bps  10 menit= 360000 token
EnCodec 24 kHz 24 kbps   f=  75.0000 Hz  token/s= 2400.00  bitrate= 24000.00 bps  10 menit=1440000 token
Mimi (Moshi, Q=8)        f=  12.5000 Hz  token/s=  100.00  bitrate=  1100.00 bps  10 menit=  60000 token
Mimi (Q=32)              f=  12.5000 Hz  token/s=  400.00  bitrate=  4400.00 bps  10 menit= 240000 token
DAC 44.1 kHz             f=  86.1328 Hz  token/s=  775.20  bitrate=  7751.95 bps  10 menit= 465120 token
SoundStream tanpa RVQ: satu VQ 80 bit/frame butuh 2**80 = 1.2089e+24 entri; RVQ 8x1024 = 8192
durasi  600 s: Inggris 150 kpm x 1,234 =  1851.00 token; Indonesia 150 kpm x 1,642 (o200k) =  2463.00 token; Moshi 3-4 tok/s = 1800-2400
rasio Mimi (60000) : teks = 24.36x (Indonesia), 32.41x (Inggris); EnCodec 6 kbps (360000) : teks = 146.2x / 194.5x
harga gpt-realtime-2.1 per 1 juta token (24 Des 2026): {'audio_in': 32.0, 'audio_out': 64.0, 'teks_in': 4.0, 'teks_out': 24.0, 'cached_audio': 0.4, 'cached_teks': 0.4}
audio input per giliran (20 giliran, 12 s / 18 s): [120, 600, 1080, 1560] ... 9240
tanpa cache {'in_audio': 93600, 'in_teks': 21970, 'in_audio_cached': 0, 'in_teks_cached': 0, 'out_audio': 7200, 'out_teks': 1260, 'usd': 3.5741}
cache {'in_audio': 2400, 'in_teks': 500, 'in_audio_cached': 91200, 'in_teks_cached': 21470, 'out_audio': 7200, 'out_teks': 1260, 'usd': 0.6149}
gpt-realtime-2.1-mini tanpa cache 1.0962
GPT-Live-1.2 audio 10 menit aktif: $ 0.5 + backend
Gemini Live Duplex 1, 10 menit audio: $ 0.9 + thinking token
Gemini Live 1 per menit audio (user 4 menit x 0,005 + model 6 menit x 0,018): $ 0.128
Laju token tersirat Gemini Live: input 27.78 tok/s; output 25.0 tok/s; dok. audio: 32 tok/s
10 menit teks @3,5 tok/s = 2100 token; token audio penagihan OpenAI = 9600 (pengguna 2.400 + asisten 7.200)
```

Kunci Latihan 35.1 (6 menit, 12 giliran, pengguna 10 s, agen 20 s, instruksi 800 token, teks agen 70 token/giliran):

```bash
..\..\.work\venv\Scripts\python.exe code\hitung_token_audio.py --latihan
```

```text
I_n audio: [100, 600, 1100, 1600, 2100, 2600, 3100, 3600, 4100, 4600, 5100, 5600]
tanpa cache {'in_audio': 34200, 'in_teks': 14220, 'in_audio_cached': 0, 'in_teks_cached': 0, 'out_audio': 4800, 'out_teks': 840, 'usd': 1.4786}
cache {'in_audio': 1200, 'in_teks': 800, 'in_audio_cached': 33000, 'in_teks_cached': 13420, 'out_audio': 4800, 'out_teks': 840, 'usd': 0.3875}
gpt-live-1.2 6 menit aktif: $ 0.3 + backend
gemini-live-duplex-1 6 menit: $ 0.54 + thinking token
```

Catatan: (1) token per kata 1,234 (Inggris) dan 1,642 (Indonesia) adalah pengukuran o200k M06; laju bicara 150 kata/menit
adalah aturan praktis. (2) Harga bertanggal 24 Des 2026 dan disimpan di satu konstanta (`HARGA`). (3) "Cache ideal" adalah
batas bawah; dokumentasi OpenAI menyebut caching best-effort. (4) Fungsi biaya memisahkan harga cached audio dan teks
(sama-sama $0,40 untuk `gpt-realtime-2.1`; $0,30 / $0,06 untuk `-mini`), sedikit berbeda dari sketsa riset yang memakai satu
harga cached; angka keluarannya identik dengan riset.

## 2. `rvq_dari_nol.py` [dijalankan, ±2 detik]

```bash
..\..\.work\venv\Scripts\python.exe code\rvq_dari_nol.py
```

```text
== Data kecil 8 titik, k=2, 3 tahap ==
MSE tahap 0 (rekonstruksi nol): 21.0
tahap 1: codebook=[[0.5, 0.5], [4.5, 4.5]] idx=[0, 0, 0, 0, 1, 1, 1, 1] mse=0.500000
tahap 2: codebook=[[0.166667, 0.166667], [-0.5, -0.5]] idx=[1, 0, 0, 0, 1, 0, 0, 0] mse=0.333333
tahap 3: codebook=[[0.0, 0.0], [0.0, 0.0]] idx=[1, 0, 0, 0, 1, 0, 0, 0] mse=0.333333
== Data lab: 5 titik pertama == [[-4.189847007, -1.075019379], [2.415453827, -1.38293767], [-0.204405257, 2.933741144], [-2.030962319, -1.970721674], [2.091733845, -0.631596483]]
MSE tahap 0: 5.888756 | varians total di sekitar rata-rata: 5.887406
k= 2: s1=3.242364  s2=1.230130  s3=0.701605  s4=0.372415  s5=0.224819  s6=0.120290
k= 4: s1=0.869517  s2=0.331405  s3=0.113997  s4=0.044188  s5=0.019936  s6=0.009280
k= 8: s1=0.515855  s2=0.104090  s3=0.021114  s4=0.005189  s5=0.001082  s6=0.000236
k=16: s1=0.260114  s2=0.021802  s3=0.002228  s4=0.000298  s5=0.000034  s6=0.000003
k=4 tahap 1 codebook: [[-2.715322, -0.995255], [-0.019117, 2.020731], [-1.418436, -1.130006], [2.100985, -0.959564]]
k=4 tahap 2 codebook: [[-0.650733, -0.498497], [-0.408555, 0.759261], [0.424878, 0.339786], [0.376629, -0.625574]]
k=4 idx 5 titik pertama per tahap: [[0, 3, 1, 2, 3], [0, 3, 1, 0, 2], [0, 2, 2, 3, 0]]
tahap 1 menghapus 85.2% error (k=4)
VQ penuh  16 centroid (4 bit): mse=0.260114  vs RVQ 2x4: mse=0.331405  | entri codebook 16 vs 8
VQ penuh  64 centroid (6 bit): mse=0.047086  vs RVQ 3x4: mse=0.113997  | entri codebook 64 vs 12
```

Semua angka identik dengan riset R35 §4.2 dan dengan `VEC.rvq`/`VEC.kmeans` di browser (selftest lab-rvq). Catatan kasus
kecil tahap 3: kedua centroid bernilai (0, 0) — satu tepat nol, satu berbeda ±1e-17 akibat pembulatan floating-point —
sehingga indeks `[1, 0, 0, 0, 1, 0, 0, 0]` "memilih" entri 1 hanya karena derau numerik. Secara isi kedua entri kembar dan
tahap itu tidak membawa informasi (kode mati); halaman dan lab memakai definisi "tidak terpilih atau kembar".

## 3. `lab_vectors.py` [dijalankan, < 1 detik]

```bash
..\..\.work\venv\Scripts\python.exe code\lab_vectors.py
```

```text
== Pipecat waterfall == total 1293.0
berantai default 1293.0 | LLM TTFB 300: 943.0 | endpointing 800: 1793.0
agregasi 8 token @60 tok/s = 133.3333 ms
langsung (VAD 500 + Qwen3-Omni 234): 937.0 | VAD 200: 637.0 | full-duplex Moshi praktik (eot 0, model 200): 403.0 | Qwen3-Omni 4 konkurensi (728): 1431.0
default Qwen3-Omni 1 konkurensi  TTFA=234.0000 ms  t_frame=21.1429  stall=0.0000  selesai=5034.0000  rt_ok=True  ready[1..5]=[231.0, 252.1429, 273.2857, 294.4286, 315.5714]
4 konkurensi                     TTFA=728.0000 ms  t_frame=24.0000  stall=0.0000  selesai=5528.0000  rt_ok=True  ready[1..5]=[723.0, 747.0, 771.0, 795.0, 819.0]
6 konkurensi                     TTFA=1172.0000 ms  t_frame=27.0909  stall=0.0000  selesai=5972.0000  rt_ok=True  ready[1..5]=[1167.0, 1194.0909, 1221.1818, 1248.2727, 1275.3636]
chunk 4 frame                    TTFA=297.4286 ms  t_frame=21.1429  stall=0.0000  selesai=5097.4286  rt_ok=True  ready[1..5]=[231.0, 252.1429, 273.2857, 294.4286, 315.5714]
chunk 4 + lookahead 1            TTFA=382.0000 ms  t_frame=21.1429  stall=0.0000  selesai=5182.0000  rt_ok=True  ready[1..5]=[231.0, 252.1429, 273.2857, 294.4286, 315.5714]
n_lead 5 token teks              TTFA=287.3333 ms  t_frame=21.1429  stall=0.0000  selesai=5087.3333  rt_ok=True  ready[1..5]=[284.3333, 305.4762, 326.619, 347.7619, 368.9048]
Thinker lambat 2 tok/s           TTFA=234.0000 ms  t_frame=21.1429  stall=3390.1429  selesai=8424.1429  rt_ok=True  ready[1..5]=[231.0, 252.1429, 273.2857, 681.1429, 702.2857]
Talker lambat 15 tok/s           TTFA=234.0000 ms  t_frame=80.6667  stall=39.3333  selesai=5073.3333  rt_ok=False  ready[1..5]=[231.0, 311.6667, 392.3333, 473.0, 553.6667]
duplex giliran     {}                     {'jeda_s': 0.16, 'model_mulai_s': 2.56, 'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 25, 'frame_bicara_model': 33, 'overlap_s': 0.0, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 0
duplex sela        {}                     {'waktu_berhenti_s': 0.16, 'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 20, 'frame_bicara_model': 45, 'overlap_s': 0.16, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 2
duplex sela        {'reaksi': 4}          {'waktu_berhenti_s': 0.32, 'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 20, 'frame_bicara_model': 47, 'overlap_s': 0.32, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 4
duplex backchannel {}                     {'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 50, 'frame_bicara_model': 19, 'overlap_s': 0.24, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 3
duplex giliran     {'mode': 'half'}       {'jeda_s': 0.5, 'model_mulai_s': 2.9, 'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 25, 'frame_bicara_model': 33, 'overlap_s': 0.0, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 0
duplex sela        {'mode': 'half'}       {'waktu_berhenti_s': 0.24, 'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 20, 'frame_bicara_model': 46, 'overlap_s': 0.24, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 3
duplex backchannel {'mode': 'half'}       {'frame': 75, 'token_per_langkah': 17, 'token_total': 1275, 'token_per_detik': 212.5, 'frame_bicara_user': 50, 'frame_bicara_model': 14, 'overlap_s': 0.0, 'latensi_teoretis_ms': 160} | frame model selama pengguna bicara: 0
teks batin contoh: {'frame': 42, 'pad': 27, 'epad': 5, 'token_kata': 10, 'frac_pad': 0.6429}
```

Semua vektor sama dengan sidecar riset (`vektor_uji_latensi`, `vektor_uji_thinker_talker`, `vektor_uji_duplex`).
Keputusan desain skenario duplex yang tidak ditentukan riset (tidak memengaruhi vektor uji pada reaksi 2): durasi jawaban
model dipertahankan (giliran 33 frame, sela 23 frame, backchannel 16 frame) sehingga awal jawaban bergeser mengikuti
reaksi atau ambang VAD; pada skenario sela jawaban mulai 2 langkah setelah pengguna diam (mode full) seperti riset.
Mode half-duplex: ambang hening VAD 500 ms (contoh dokumentasi OpenAI) dan deteksi bicara 240 ms (ilustratif).

## 4. `introspeksi_codec.py` [dijalankan; bobot acak, hanya shape; ±3–15 detik, ±0,5 GB RAM]

```bash
..\..\.work\venv\Scripts\python.exe code\introspeksi_codec.py
```

```text
transformers 5.27.1 | torch 2.16.0+cpu
MimiConfig: num_quantizers 32 | codebook_size 2048 | frame_rate 12.5 | frame_size 1920 | upsampling_ratios [8, 6, 5, 4] | sampling_rate 24000
Mimi acak: 79,308,609 parameter + 16,842,987 elemen buffer (codebook RVQ disimpan sebagai buffer)
Mimi encode  1 s -> audio_codes (1, 8, 13)  dtype torch.int64
Mimi encode  2 s -> audio_codes (1, 8, 25)  dtype torch.int64
Mimi encode 10 s -> audio_codes (1, 8, 125)  dtype torch.int64
Mimi decode 125 frame -> audio_values (1, 1, 240000) (kelipatan 1.920 sampel)
EncodecConfig: frame_rate 75 | hop_length 320 | codebook_size 1024 | target_bandwidths (1.5, 3.0, 6.0, 12.0, 24.0)
EnCodec encode 1 s, bandwidth=None -> audio_codes (1, 1, 2, 75)
EnCodec encode 1 s, bandwidth=1.5 -> audio_codes (1, 1, 2, 75)
EnCodec encode 1 s, bandwidth=6.0 -> audio_codes (1, 1, 8, 75)
EnCodec encode 1 s, bandwidth=24.0 -> audio_codes (1, 1, 32, 75)
DacConfig 44,1 kHz: frame_rate 87 (properti = ceil(fs/hop); 44100/512 = 86.1328125)
signature MimiModel.encode: (self, input_values: torch.Tensor, padding_mask: torch.Tensor | None = None, num_quantizers: float | None = None, encoder_cache: transformers.cache_utils.Cache | None = None, padding_cache: transformers.models.mimi.modeling_mimi.MimiConv1dPaddingCache | None = None, use_streaming: bool | None = None, **kwargs: Unpack[transformers.utils.generic.TransformersKwargs]) -> transformers.models.mimi.modeling_mimi.MimiEncoderOutput
selesai 4.3 s
```

Tidak ada unduhan bobot. Introspeksi tambahan (26 Des 2026): `MimiConfig()` default juga berisi `num_semantic_quantizers` 1
dan `sliding_window` 250 — konsisten dengan split RVQ (1 quantizer semantik) dan konteks 250 frame di paper Moshi.
Properti `DacConfig.frame_rate` dihitung `math.ceil(sampling_rate / prod(upsampling_ratios))`, jadi untuk DAC 44,1 kHz
bernilai 87, bukan 86,1328 (catatan AI Voice yang dikutip riset R35 kini dicek sendiri).

## 5. `buat_aset_tabel_omni.py` [dijalankan, < 1 detik]

```bash
..\..\.work\venv\Scripts\python.exe code\buat_aset_tabel_omni.py
```

```text
assets\models\tabel-omni.js: 17 baris, 7.0 KB
akses: {'bobot-tersedia': 10, 'belum-ada': 2, 'api-tertutup': 5}
pola : {'full-duplex': 6, 'thinker-talker': 3, 'audio-masuk': 3, 'lainnya': 3, 'speech-to-speech': 1, 'turn-based': 1}
  Moshi (moshiko/moshika)                    bobot-tersedia  full-duplex
  Qwen2.5-Omni-7B                            bobot-tersedia  thinker-talker
  Qwen3-Omni-30B-A3B                         bobot-tersedia  thinker-talker
  Qwen3.5-Omni                               belum-ada       thinker-talker
  MiniCPM-o 4.5                              bobot-tersedia  full-duplex
  DuplexOmni                                 belum-ada       full-duplex
  NVIDIA NemotronLabs VoiceChat 11B          bobot-tersedia  full-duplex
  Fish Audio realtime1-mini-thinker / -atd   bobot-tersedia  audio-masuk
  Gemma 4 E4B-it                             bobot-tersedia  audio-masuk
  Kimi-Audio-7B-Instruct                     bobot-tersedia  lainnya
  Step-Audio-2-mini                          bobot-tersedia  lainnya
  Voxtral-Mini-3B-2507                       bobot-tersedia  audio-masuk
  gpt-realtime-2.1 / -mini                   api-tertutup    speech-to-speech
  gpt-live-1.2                               api-tertutup    full-duplex
  gemini-live-1                              api-tertutup    turn-based
  gemini-live-duplex-1                       api-tertutup    full-duplex
  gemini-4-live                              api-tertutup    lainnya
```

Sumber dan lisensi aset: `assets/models/tabel-omni.NOTICE.md`.

## 6. `realtime_contoh.py` [tidak dijalankan: butuh kunci API OpenAI berbayar dan internet]

Klien WebSocket satu giliran: `session.update` (VAD dimatikan), `input_audio_buffer.append` per 1 detik PCM 24 kHz,
`input_audio_buffer.commit`, `response.create`, lalu menyimpan `response.output_audio.delta` dan mencetak `usage` dari
`response.done`. Event dan field disalin dari dokumentasi OpenAI yang dibuka riset R35 (24 Des 2026). Yang sudah dicek tanpa
jaringan: sintaks (`py_compile`) dan impor modul dengan websockets 17.4 yang dipasang di folder scratch
(`.work/scratch/build-M35/pylib`, bukan venv bersama), serta signature `websockets.asyncio.client.connect`. Mematikan VAD
dengan `"turn_detection": None` mengikuti kalimat dokumentasi ("optional and can be turned off") dan belum diuji pada sesi
percakapan.

```bash
pip install "websockets>=14"
set OPENAI_API_KEY=...
python code\realtime_contoh.py      # butuh pertanyaan_24khz.wav (mono, 16-bit, 24 kHz)
```
