"""introspeksi_codec.py — bentuk token Mimi dan EnCodec di transformers, dengan bobot ACAK (M35).

Tujuannya memeriksa laju frame, jumlah codebook, dan shape kode, bukan mutu suara: model dibuat dari config default
(MimiConfig, EncodecConfig) tanpa mengunduh bobot. Audio masukan berupa derau acak.
Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\introspeksi_codec.py
Tingkat verifikasi: [dijalankan] (bobot acak, CPU, ±5-15 detik, ±0,5 GB RAM).
"""
from __future__ import annotations

import inspect
import time

import torch
import transformers
from transformers import DacConfig, EncodecConfig, EncodecModel, MimiConfig, MimiModel

torch.set_num_threads(4)
torch.manual_seed(0)
t0 = time.perf_counter()
print("transformers", transformers.__version__, "| torch", torch.__version__)

cfg = MimiConfig()
print("MimiConfig: num_quantizers", cfg.num_quantizers, "| codebook_size", cfg.codebook_size, "| frame_rate", cfg.frame_rate,
      "| frame_size", cfg.frame_size, "| upsampling_ratios", cfg.upsampling_ratios, "| sampling_rate", cfg.sampling_rate)
m = MimiModel(cfg).eval()                                     # bobot acak: hanya untuk shape
n_param = sum(p.numel() for p in m.parameters())
n_buf = sum(b.numel() for b in m.buffers())
print(f"Mimi acak: {n_param:,} parameter + {n_buf:,} elemen buffer (codebook RVQ disimpan sebagai buffer)")
with torch.no_grad():
    for detik in (1, 2, 10):
        x = torch.randn(1, 1, 24000 * detik) * 0.1
        kode = m.encode(x, num_quantizers=8).audio_codes      # (batch, Q, frame)
        print(f"Mimi encode {detik:2d} s -> audio_codes {tuple(kode.shape)}  dtype {kode.dtype}")
    y = m.decode(kode).audio_values                           # kode 10 s terakhir
    print(f"Mimi decode 125 frame -> audio_values {tuple(y.shape)} (kelipatan 1.920 sampel)")

ecfg = EncodecConfig()
print("EncodecConfig: frame_rate", ecfg.frame_rate, "| hop_length", ecfg.hop_length, "| codebook_size", ecfg.codebook_size,
      "| target_bandwidths", ecfg.target_bandwidths)
e = EncodecModel(ecfg).eval()
with torch.no_grad():
    x = torch.randn(1, 1, 24000) * 0.1
    for bw in (None, 1.5, 6.0, 24.0):
        o = e.encode(x, bandwidth=bw) if bw is not None else e.encode(x)
        print(f"EnCodec encode 1 s, bandwidth={bw} -> audio_codes {tuple(o.audio_codes.shape)}")
dcfg = DacConfig(sampling_rate=44100, hop_length=512, n_codebooks=9)   # hanya config, tanpa model
print(f"DacConfig 44,1 kHz: frame_rate {dcfg.frame_rate} (properti = ceil(fs/hop); 44100/512 = {44100 / 512})")
print("signature MimiModel.encode:", inspect.signature(MimiModel.encode))
print(f"selesai {time.perf_counter() - t0:.1f} s")
