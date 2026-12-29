# vlm-artefak

Artefak inferensi CPU dari dua model publik kecil, ditambah tujuh gambar sintetis buatan sendiri, untuk lab modul M34
(Vision–Language Models). Tidak ada bobot model di aset ini; yang disimpan hanya keluaran inferensi yang sudah dipadatkan.

| Bagian | Sumber | Lisensi | Revisi |
|---|---|---|---|
| `smol` (token gambar, hidden state, logit lens, attention, jawaban greedy) | [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | Apache-2.0 | `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` |
| `clip` (vektor gambar dan label ternormalisasi, 512-d) | [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | MIT | `1a25a446712ba5ee05982a381eed697ef9b435cf` |
| `gambar` (7 PNG 512 × 512) | dibuat sendiri dengan Pillow (`code/gambar_lab.py`), bentuk dan teks sintetis | bebas hak cipta (karya builder kursus) | — |

Lisensi dan revisi dicek riset R34 di repositori resmi (HF API) pada 24 Des 2026; model dimuat dari cache `.work/cache/hf`
dengan revisi yang sama.

**Tanggal pembuatan:** 26 Des 2026. **Lingkungan:** Python 3.12.10, torch 2.16.0+cpu, transformers 5.27.1, Pillow 13.0.0, numpy 2.5.5,
`torch.set_num_threads(4)`, float32 di CPU.

**Perintah pembuat** (dari `modules/m34-vision-language/`, `HF_HUB_OFFLINE=1`):

```text
python code/kontrastif_cpu.py            # -> code/keluaran/clip_artefak.json
python code/vlm_cpu.py --bagian ekstraksi # -> code/keluaran/vlm_ekstraksi.json + gambar/*.png
python code/vlm_cpu.py --bagian jawaban   # -> code/keluaran/vlm_jawaban.json
python code/buat_aset.py                  # -> assets/models/vlm-artefak.js
```

**Isi dan perubahan**
- `smol`: satu forward SmolVLM-256M atas gambar `rumah_matahari` tanpa ubin (64 token gambar), prompt "Describe this image in one sentence."
  + jawaban tetap "In this image we can see a house and the sun." (jawaban greedy model sendiri). Attention eager 30 layer × 9 head dari
  13 posisi query (':' sebelum jawaban + 12 token jawaban) ke 64 posisi gambar, **dipadatkan ke uint8 dengan skala per baris**
  (galat maks 0,0012 = 0,2% dari nilai maksimum baris); massa attention ke gambar dan ke token pertama, serta peluang logit lens
  9 kata sasaran, dipadatkan ke uint16 (× 65.535). Koordinat PCA 3D dihitung di Python (numpy SVD) untuk 31 layer: layer 0 memakai
  64 token gambar + 30 embedding kata (mode mentah dan dinormalisasi), layer 1–30 memakai 64 posisi gambar + 24 posisi teks
  sesudah gambar (dinormalisasi). Logit lens: norm akhir + `lm_head` untuk layer 0–29; layer 30 langsung `lm_head`, karena
  `hidden_states[30]` sudah melewati norm akhir (dicek: `logits == lm_head(hidden_states[30])`).
- `clip`: vektor ternormalisasi 7 gambar dan 29 label (18 label riset R34 + 11 label tambahan builder: warna Inggris/Indonesia
  dan bentuk), float32 tanpa kompresi. `logit_scale.exp()` = 100,0.
- Angka uji riset R34 §7.2–7.4 dihitung ulang dari data terkompresi oleh `buat_aset.py` dan `VAI.m34.selftest()`.

**Ukuran:** ±729 KB (batas 1,5 MB per aset).
