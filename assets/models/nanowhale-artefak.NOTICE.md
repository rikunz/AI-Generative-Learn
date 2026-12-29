# nanowhale-artefak

Artefak inferensi CPU dari model **HuggingFaceTB/nanowhale-100m** (https://huggingface.co/HuggingFaceTB/nanowhale-100m),
revisi `6a3bed5ff8f3ffa23238e146caa003191e6f3c0a`, lisensi **Apache-2.0** (dicek riset M17/M19 di repositori resmi, 24 Des 2026). Bobot model **tidak**
didistribusikan; aset hanya memuat hasil inferensi.

- **Dibuat:** 24 Des 2026 oleh orchestrator (aset pra-gelombang 3, FOUNDATION-SPEC §5), di CPU, tanpa training.
- **Cara:** forward pass tulis-ulang riset M19 (`.work/scratch/riset-M19/code/nanowhale_port.py`, dibaca dari
  `modeling_deepseek_v4.py` rev 6a3bed5; `trust_remote_code` tidak dipakai karena kelas native transformers 5.27.1 gagal
  mereproduksi model: loss 11,62). Sebelum ekstraksi diperiksa: loss teks contoh R19 = 2.9495 (acuan 2,95) dan
  routing kalimat uji 1–2 identik dengan sidecar R19.
- **Isi:** `routing` = salinan sidecar `research/data/R19-mixture-of-experts.json` → `routing_nanowhale` (4 kalimat uji +
  pembanding bobot acak, statistik kategori, uji permutasi); `kv` = untuk 2 kalimat uji pertama, per layer (8): K (= V, satu
  KV head, 96 dimensi, 32 dimensi RoPE) pasca-RoPE int8 per token (kv = kv_q · kv_scale) dan peluang attention 8 head uint8 (p = att_u8/255).
- **Arsitektur (catatan riset):** bukan MLA laten. MoE gaya DeepSeek-V4: skor sqrtsoftplus, noaux_tc, 1 shared expert, 4 expert
  routed top-2; attention 1 KV head dengan K = V; proyeksi Q/O low-rank.
- **Perubahan:** kuantisasi int8/uint8 untuk ukuran; tidak ada perubahan lain.
