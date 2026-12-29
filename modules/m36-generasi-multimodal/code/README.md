# M36 · Kode pendamping — Generasi Gambar & Video di dalam LLM

Semua skrip berjalan di venv kursus (Python 3.12.10, numpy 2.5.5, torch 2.16.0+cpu, transformers 5.27.1) dan
tidak mengunduh apa pun. Jalankan dari folder ini:

```bash
cd modules/m36-generasi-multimodal/code
..\..\..\.work\venv\Scripts\python.exe <skrip>.py [opsi]
```

RNG = `project/llm_mini/rng.py` (mulberry32 + Box–Muller), replika bit-per-bit `IMG.rng` di browser. Karena itu
gambar sintetis, token, sampel n-gram, dan titik derau di sini **identik** dengan readout lab di halaman.
Tidak ada training neural di modul ini: k-means dan n-gram adalah hitungan non-neural (CURRICULUM §5), dan
kepala diffusion memakai velocity eksak Gaussian mixture.

| Berkas | Tingkat | Isi | Waktu (satu mesin, beban 4 agent paralel) |
|---|---|---|---|
| `vq_gambar_mainan.py` | `[dijalankan]` | gambar sintetis 32×32 → patch → k-means → token → rekonstruksi (Lab 36.2) | ±0,3–0,4 s |
| `ar_token_gambar.py` | `[dijalankan]` | dataset 200 adegan 8×8, tabel n-gram 5 mode, sampel raster, cek sah (Lab 36.3) | ±0,4 s; `--statistik` ±1,1–1,4 s |
| `kepala_diffusion_mainan.py` | `[dijalankan]` | galat kuantisasi eksak, flow-Euler dan DDIM dengan velocity eksak, energy distance (Lab 36.4) | ±1,5–1,9 s |
| `masker_transfusion.py` | `[dijalankan]` | masker attention kausal vs Transfusion (dua arah di dalam gambar) | ±0,3 s |
| `hitung_token_video.py` | `[dijalankan]` | kalkulator token dan FLOP video (Lab 36.5) | ±0,1 s |
| `kepala_diffusion_torch.py` | `[introspeksi]` | kepala diffusion gaya MAR di PyTorch: shape, aliran gradien ke `z`, hitungan parameter; **tanpa training** | ±4 s (impor torch) |
| `introspeksi_vqvae.py` | `[introspeksi]` | default config tokenizer Janus, Emu3, Chameleon di transformers; bobot tidak diunduh | ±9 s (impor transformers) |
| `buat_tabel_generasi.py` | `[dijalankan]` | pembuat aset `assets/models/tabel-generasi.js` dari sidecar riset R36 | ±0,1 s |

Semua angka di bawah adalah keluaran nyata (26 Des 2026) dan sama dengan vektor uji riset
`research/R36-generasi-multimodal.md` §7 serta sidecar `research/data/R36-generasi-multimodal.json`.
Selisih satu-satunya: jarak ke pusat mode terdekat dari (0,5; −0,3) tercetak 0.111160, riset menulis 0,111159
karena menghitungnya dari koordinat yang sudah dibulatkan 6 desimal.

## 1. `vq_gambar_mainan.py` — gambar menjadi token diskret `[dijalankan]`

```text
$ python vq_gambar_mainan.py --semua
gambar 32x32x3, bit mentah (8 bit per nilai): 24576
piksel (0,0): [0.37737, 0.576561, 0.935289]  rata-rata kanal: [0.462265, 0.577127, 0.607328]
 p   K token iter kode          MSE  PSNR(dB) bit/gambar  rasio angka di codebook
 4   4    64    3    4    0.0171739   17.6513        128  192.0               192
 4   8    64    2    8   0.00662943   21.7852        192  128.0               384
 4  16    64    1   16   0.00241697   26.1673        256   96.0               768
 4  32    64    1   32  0.000164054   37.8501        320   76.8              1536
 2  16   256    2   16   0.00214796   26.6797       1024   24.0               192
 2  64   256    3   64   0.00020003   36.9891       1536   16.0               768
 8   8    16    1    8   0.00694704   21.5820         48  512.0              1536
 8  16    16    1   16            0       inf         64  384.0              3072

$ python vq_gambar_mainan.py
gambar 32x32x3, bit mentah (8 bit per nilai): 24576
piksel (0,0): [0.37737, 0.576561, 0.935289]  rata-rata kanal: [0.462265, 0.577127, 0.607328]
p = 4, K = 16: N = 64 token, iterasi Lloyd = 1, kode terpakai = 16
MSE = 0.00241697, PSNR = 26.1673 dB, bit/token = 4, bit/gambar = 256, rasio = 96.0x
16 token pertama (urutan raster): [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 1, 1, 0]

$ python vq_gambar_mainan.py --p 2 --K 64
...
p = 2, K = 64: N = 256 token, iterasi Lloyd = 3, kode terpakai = 64
MSE = 0.00020003, PSNR = 36.9891 dB, bit/token = 6, bit/gambar = 1536, rasio = 16.0x
16 token pertama (urutan raster): [0, 0, 0, 50, 50, 50, 32, 32, 32, 32, 24, 32, 24, 24, 24, 24]
```

Baris p = 8, K = 16 adalah jebakan edukatif: K sama dengan jumlah patch, jadi codebook menghafal gambar (MSE 0).

## 2. `ar_token_gambar.py` — n-gram atas token gambar `[dijalankan]`

```text
$ python ar_token_gambar.py --statistik
hitung token: langit 6586, matahari 140, awan 154, rumput 4672, dinding 832, atap 416 (total 12800); adegan sah 200/200
konteks unik: bigram 7, trigram 26, 9gram 415, 2d 29, 2d_baris 73
mode         T=0.5  sah/unik   T=1.0  sah/unik   T=1.5  sah/unik
bigram         1 / 25            4 / 85            6 / 83
trigram        0 / 31            4 / 92            3 / 89
9gram          0 / 25            7 / 96            1 / 100
2d            41 / 16           60 / 75           29 / 90
2d_baris      99 / 18           85 / 96           26 / 100

$ python ar_token_gambar.py                 # mode 2d, T = 1, seed 7
mode 2d, T = 1.0, seed 7: log p = -24.285741, sah = False
16 token awal: [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
. . o . . . . .
. . . . . . . .
. . . ^ . . . .
. . . # . . . .
. ~ ~ ^ ^ . . .
. . . # # . . o
. . . # # . . .
. . . # # . . .

$ python ar_token_gambar.py --mode bigram
mode bigram, T = 1.0, seed 7: log p = -21.669781, sah = False
16 token awal: [0, 0, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0]
. . ^ ^ ^ ^ ^ .
. . . . . . . .
. . . ^ . o . .
. . . . . " " "
" " " " " " " "
" " " " " " " "
" " " " " " " "
" " " " " " " "

$ python ar_token_gambar.py --mode 2d_baris
mode 2d_baris, T = 1.0, seed 7: log p = -10.368359, sah = True
16 token awal: [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
. . o . . . . .
. . . . . . . .
. . . ^ . . . .
. . . # . . . .
. . . # . . . .
. . . # . . . .
" " " " " " " "
" " " " " " " "
```

(Dua baris pertama keluaran, hitung token dan konteks unik, sama di setiap pemanggilan dan tidak diulang di atas.)
Sampel 2D + baris seed 7 sah menurut aturan, tetapi rumahnya selebar satu kolom dengan tiga baris dinding:
bentuk yang tidak pernah ada di data.

## 3. `kepala_diffusion_mainan.py` — diskret vs kepala diffusion `[dijalankan]`

```text
$ python kepala_diffusion_mainan.py
(A) kuantisasi grid B x B di [-2,2]^2
  B     K  bit   delta  galat eksak  delta^2/6 entropi(bit) sel>1e-6
  2     4    2  2.0000     0.573070   0.666667       2.0000        4
  4    16    4  1.0000     0.271445   0.166667       3.7302       16
  8    64    6  0.5000     0.065210   0.041667       4.8115       32
 16   256    8  0.2500     0.010930   0.010417       4.9846      100
 32  1024   10  0.1250     0.002604   0.002604       6.3614      276
 64  4096   12  0.0625     0.000651   0.000651       8.2032      960

(B) kepala flow, velocity eksak, Euler t: 1 -> 0
dari (0.0, 0.0): S=1: (-0.000000, 0.000000)  S=2: (-0.000000, -0.000000)  S=5: (0.000000, -0.000000)  S=20: (-0.000000, -0.000000)  S=100: (-0.000000, -0.000797)  | jarak ke pusat mode terdekat (S=100) 1.499203
dari (0.5, -0.3): S=1: (0.000000, 0.000000)  S=2: (0.511219, -0.306732)  S=5: (1.068519, -0.907565)  S=20: (1.044399, -0.953409)  S=100: (1.045930, -0.950481)  | jarak ke pusat mode terdekat (S=100) 0.111160
dari (-1.2, 0.8): S=1: (0.000000, 0.000000)  S=2: (-0.901339, 0.601154)  S=5: (-1.079501, 1.023295)  S=20: (-1.114855, 1.035248)  S=100: (-1.130286, 1.040954)  | jarak ke pusat mode terdekat (S=100) 0.072361
dari (2.0, 2.0): S=1: (0.000000, 0.000000)  S=2: (0.935569, 0.935569)  S=5: (1.097849, 1.097849)  S=20: (1.167498, 1.167498)  S=100: (1.195826, 1.195826)  | jarak ke pusat mode terdekat (S=100) 0.191154
DDIM (linear 1.000, trailing), timestep S=5: [999, 799, 599, 399, 199]
dari (0.5, -0.3): S=1: (0.003599, -0.002160)  S=5: (0.870340, -0.522318)  S=50: (1.049249, -0.969031)
dari (-1.2, 0.8): S=1: (-0.008638, 0.005759)  S=5: (-1.098163, 0.742513)  S=50: (-1.112723, 1.041754)

energy distance terhadap 400 sampel data (Rng(12)); derau awal Rng(11)
flow  : S=1: 1.04957  S=2: 0.41808  S=5: 0.10438  S=10: 0.09058  S=20: 0.08651  S=50: 0.08537
diskret: B=4: 0.26411  B=8: 0.19763  B=16: 0.12387  B=32: 0.10188
data vs data (Rng(13) vs Rng(12)): 0.06514
```

Titik awal tepat (0, 0) adalah titik pelana karena simetri: ia hampir tidak bergerak (S = 100: (0; −0,0008)).

## 4. `masker_transfusion.py` — masker teks + gambar `[dijalankan]`

```text
$ python masker_transfusion.py
baris = query (yang melihat), kolom = key (yang dilihat)
#  = boleh di masker kausal   +  = tambahan dua arah di dalam gambar   .  = ditutup

       t1 t2 t3 <i p1 p2 p3 p4 </ t4
    t1  #  .  .  .  .  .  .  .  .  .
    t2  #  #  .  .  .  .  .  .  .  .
    t3  #  #  #  .  .  .  .  .  .  .
 <img>  #  #  #  #  .  .  .  .  .  .
    p1  #  #  #  #  #  +  +  +  .  .
    p2  #  #  #  #  #  #  +  +  .  .
    p3  #  #  #  #  #  #  #  +  .  .
    p4  #  #  #  #  #  #  #  #  .  .
</img>  #  #  #  #  #  #  #  #  #  .
    t4  #  #  #  #  #  #  #  #  #  #

pasangan boleh: kausal 55, Transfusion 61 (+6 di dalam gambar)
p1 melihat: ['t1', 't2', 't3', '<img>', 'p1', 'p2', 'p3', 'p4']
t4 melihat: ['t1', 't2', 't3', '<img>', 'p1', 'p2', 'p3', 'p4', '</img>', 't4']
```

## 5. `hitung_token_video.py` — token dan FLOP video `[dijalankan]`

```text
$ python hitung_token_video.py --tabel
konfigurasi                                    frame    T   h   w   token  attn FLOP/lapis (d)
Wan 2.1 720p, 81 f @16 fps, rs8 p2 rt4            81   21  45  80   75600  1.1705e+14 (5120)
Wan 2.1 480x832, 81 f                             81   21  30  52   32760  2.1979e+13 (5120)
5 s @24 fps 720p, rs8 p2 rt4                     121   31  45  80  111600  2.5507e+14 (5120)
5 s @24 fps 720p, rs8 p2 rt1                     120  120  45  80  432000  3.8221e+15 (5120)
5 s @24 fps 720p, rs16 p1 rt4                    121   31  45  80  111600  1.0203e+14 (2048)
5 s @24 fps 512x768, rs32 p1 rt8 (gaya LTX-2)    121   16  16  24    6144  6.1848e+11 (4096)
5 s @24 fps 512x512, rs8 rt4 diskret (Emu3)      120   30  64  64  122880  - (122880 langkah AR)

$ python hitung_token_video.py              # 5 s, 24 fps, 720x1280, rs 8, rt 4, p 2, d 5120
frame 121, frame laten T = 31, grid 45 x 80, token N = 111600
attention/lapis = 2.55069e+14 FLOP, linear/lapis = 7.02126e+13 FLOP, porsi attention = 0.7841
attention relatif gambar 1024^2: 742.35x
langkah berurutan: diffusion 100 (S 50 x CFG 2), AR diskret 111600

$ python hitung_token_video.py --rt 1
frame 120, frame laten T = 120, grid 45 x 80, token N = 432000
attention/lapis = 3.82206e+15 FLOP, linear/lapis = 2.71791e+14 FLOP, porsi attention = 0.9336
attention relatif gambar 1024^2: 11123.66x
langkah berurutan: diffusion 100 (S 50 x CFG 2), AR diskret 432000

$ python hitung_token_video.py --preset wan21
preset wan21 {'detik': 5, 'fps': 16, 'H': 720, 'W': 1280, 'rs': 8, 'rt': 4, 'p': 2, 'd': 5120}
frame 81, frame laten T = 21, grid 45 x 80, token N = 75600
attention/lapis = 1.17051e+14 FLOP, linear/lapis = 4.75634e+13 FLOP, porsi attention = 0.7111
attention relatif gambar 1024^2: 340.66x
langkah berurutan: diffusion 100 (S 50 x CFG 2), AR diskret 75600

$ python hitung_token_video.py --preset ltx2
preset ltx2 {'detik': 5, 'fps': 24, 'H': 512, 'W': 768, 'rs': 32, 'rt': 8, 'p': 1, 'd': 4096}
frame 121, frame laten T = 16, grid 16 x 24, token N = 6144
attention/lapis = 6.18475e+11 FLOP, linear/lapis = 2.4739e+12 FLOP, porsi attention = 0.2000
attention relatif gambar 1024^2: 2.25x
langkah berurutan: diffusion 100 (S 50 x CFG 2), AR diskret 6144

$ python hitung_token_video.py --preset emu3
preset emu3 {'detik': 5, 'fps': 24, 'H': 512, 'W': 512, 'rs': 8, 'rt': 4, 'p': 1, 'causal': False}
frame 120, frame laten T = 30, grid 64 x 64, token N = 122880
attention relatif gambar 1024^2: 900.00x
langkah berurutan: diffusion 100 (S 50 x CFG 2), AR diskret 122880
```

Preset `wan21` memakai 5 s pada 16 fps: 80 frame dibulatkan ke bentuk 4k + 1 = 81 frame, persis konfigurasi
Wan 2.1 (81 frame, `sample_fps = 16`); baris tabel pertama memakai 81/16 s dan memberi angka yang sama.

## 6. `kepala_diffusion_torch.py` — kepala diffusion gaya MAR `[introspeksi]`

Struktur mengikuti kelas resmi `SimpleMLPAdaLN` di `github.com/LTH14/mar` (`models/diffloss.py`, dibaca
26 Des 2026). Satu forward + satu backward pada bobot acak; tidak ada langkah optimizer.

```text
$ python kepala_diffusion_torch.py
z: (32, 64)  x0: (32, 16)  keluaran kepala: (32, 32)
loss awal (bobot acak) = 1.3172
gradien sampai ke backbone: True, norma = 0.1059
parameter kepala mini (lebar 128, 3 blok): 345,504
default paper/skrip (MAR-L)  z 1024, lebar 1024,  3 blok:   20,261,920 parameter
MAR-B rilis                  z  768, lebar 1024,  6 blok:   35,749,920 parameter
MAR-L rilis                  z 1024, lebar 1280,  8 blok:   72,230,432 parameter
MAR-H rilis                  z 1280, lebar 1536, 12 blok:  151,206,944 parameter
```

Konfigurasi kepala model rilis (6×1.024, 8×1.280, 12×1.536) dari perintah evaluasi di README resmi MAR;
`z` = `decoder_embed_dim` (768/1.024/1.280) dari `models/mar.py`. Hitungan tangan untuk MAR-H
(embedding waktu 2.755.584 + proyeksi z 1.967.616 + proyeksi masuk 26.112 + 12 blok × 11.807.232 +
lapis akhir 4.770.848) = 151.206.944, sama dengan keluaran di atas.

## 7. `introspeksi_vqvae.py` — tokenizer model terpadu di transformers `[introspeksi]`

```text
$ python introspeksi_vqvae.py
transformers 5.27.1
Janus      K = num_embeddings=16384, embed_dim=8, channel_multiplier=(1, 1, 2, 2, 4) -> f = 2^4 = 16
Emu3       K = codebook_size=32768, embed_dim=4, channel_multiplier=(1, 2, 2, 4) -> f = 2^3 = 8, temporal_downsample_factor=4
Chameleon  K = num_embeddings=8192, embed_dim=256, channel_multiplier=(1, 1, 2, 2, 4) -> f = 2^4 = 16, resolution=512
kelas model bisa diimpor: ChameleonForConditionalGeneration Emu3ForConditionalGeneration JanusForConditionalGeneration
JanusForConditionalGeneration.generate memuat 'generation_mode': True
parameter keyword-only (argumen umum PreTrainedConfig tidak dicetak):
  JanusVQVAEConfig(*, embed_dim: int = 8, num_embeddings: int = 16384, double_latent: bool = False, latent_channels: int = 256, in_channels: int = 3, base_channels: int = 128, channel_multiplier: list[int] | tuple[int, ...] = (1, 1, 2, 2, 4), num_res_blocks: int = 2, dropout: float | int = 0.0, initializer_range: float = 0.02, num_patches: int = 32, out_channels: int = 3, projection_dim: int = 2048, num_hidden_layers: int = 2, hidden_act: str = 'gelu', image_token_embed_dim: int = 2048)
  Emu3VQVAEConfig(*, codebook_size: int = 32768, embed_dim: int = 4, latent_channels: int = 4, double_latent: bool = False, in_channels: int = 3, out_channels: int = 3, temporal_downsample_factor: int = 4, base_channels: int = 256, channel_multiplier: list[int] | tuple[int, ...] = (1, 2, 2, 4), num_res_blocks: int = 2, attn_resolutions: list[int] | tuple[int, ...] = (3,), hidden_size: int = 1024, num_attention_heads: int = 1, attention_dropout: float | int = 0.0)
  ChameleonVQVAEConfig(*, embed_dim: int = 256, num_embeddings: int = 8192, double_latent: bool = False, latent_channels: int = 256, resolution: int = 512, in_channels: int = 3, base_channels: int = 128, channel_multiplier: list[int] | tuple[int, ...] = (1, 1, 2, 2, 4), num_res_blocks: int = 2, attn_resolutions: list[int] | None = None, dropout: float | int = 0.0, attn_type: str = 'vanilla')
```

## 8. `buat_tabel_generasi.py` — aset `tabel-generasi` `[dijalankan]`

```text
$ python buat_tabel_generasi.py
assets\models\tabel-generasi.js: 30 baris (22 terbuka, 8 tertutup), 10414 byte
per pola (kata pertama): {'a': 7, 'b': 2, 'b2': 3, 'hibrida': 1, 'c': 9, 'a/terpadu': 1, 'masked': 1, 'tidak': 4, 'c-mirip': 1, 'dinyatakan:': 1}
```

Sumber dan lisensi aset: `assets/models/tabel-generasi.NOTICE.md`.
