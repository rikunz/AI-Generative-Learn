"""Contoh suara dan nomor token untuk video v-token-suara.

  python contoh.py        -> suara/detik.wav, suara/delapan.wav, suara/semua.wav, suara/satu.wav (48 kHz, mono, PCM16) dan data.js

detik    tepat satu detik ucapan "Pelan-pelan saja", dari rekaman acuan narator videos/kit/tokoh/narator.flac (suara rancangan VoxCPM2,
         bukan rekaman orang; teksnya di narator.json). Potongannya mulai di jeda sebelum "Pelan" dan berakhir di ujung kata "saja".
         Frekuensi di atas 11 kHz dibuang, supaya versi 24.000 sampel per detik yang digambar (tiap sampel kedua) persis yang terdengar.
data.js  nomor codebook dari codec Mimi sungguhan (kyutai/mimi, CC-BY-4.0) untuk detik itu (32 codebook × 13 frame) dan untuk satu detik hening.
delapan, semua, satu   suara yang dibangun lagi oleh decoder Mimi dari 8, 32, dan 1 codebook pertama. Kerasnya apa adanya, tidak disamakan:
         dengan 1 codebook naik turun kerasnya memang hilang (korelasi selubungnya dengan aslinya 0,48; 2 codebook sudah 0,94).

Bobot Mimi dibaca dari cache Hugging Face pengguna yang sudah ada (±370 MB, tanpa unduhan). CPU, ±27 detik di laptop pembuatnya.
"""
import json
import os
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

INI = Path(__file__).resolve().parent
SR, AWAL, LAMA = 48000, 5.02, 1.0  # detik di narator.flac


def tulis(nama, x):
    (INI / "suara").mkdir(exist_ok=True)
    with wave.open(str(INI / "suara" / f"{nama}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes())


def tepi(x, detik=0.008):
    n = round(detik * SR)
    x = x.copy()
    x[:n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    x[-n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
    return x


x, sr = sf.read(INI.parents[1] / "kit" / "tokoh" / "narator.flac", dtype="float64")
assert sr == SR and x.ndim == 1
x = sosfiltfilt(butter(10, 11000, "lowpass", fs=SR, output="sos"), x)
x = sosfiltfilt(butter(2, 60, "highpass", fs=SR, output="sos"), x)
x = tepi(x[round(AWAL * SR) : round((AWAL + LAMA) * SR)])
x *= 0.8 / np.abs(x).max()
tulis("detik", x)
x24 = x[::2]
assert len(x24) == 24000

os.environ["HF_HUB_OFFLINE"] = "1"
import torch  # noqa: E402  (sesudah bagian ringan, supaya kesalahan berkas terlihat dulu)
from transformers import MimiModel  # noqa: E402

torch.set_num_threads(2)
CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "models--kyutai--mimi"  # cache pengguna, bukan HF_HOME proyek
M = MimiModel.from_pretrained(CACHE / "snapshots" / (CACHE / "refs" / "main").read_text().strip(), local_files_only=True).eval()
with torch.inference_mode():
    kode = M.encode(torch.tensor(x24, dtype=torch.float32)[None, None], num_quantizers=32).audio_codes[0]
    delapan = M.encode(torch.tensor(x24, dtype=torch.float32)[None, None], num_quantizers=8).audio_codes[0]
    assert torch.equal(kode[:8], delapan), "8 codebook pertama harus sama"
    diam = M.encode(torch.zeros(1, 1, 24000), num_quantizers=8).audio_codes[0]
    hasil = {n: M.decode(kode[None, :q]).audio_values[0, 0].numpy().astype(np.float64)[:24000] for n, q in {"satu": 1, "delapan": 8, "semua": 32}.items()}
print("bentuk kode", tuple(kode.shape), "| ukuran codebook", M.config.codebook_size, "| frame per detik", M.config.frame_rate, "| hop", 24000 / M.config.frame_rate)


def logmel(y, n=1024, h=240, m=80):
    """Log-mel sederhana, hanya untuk mengukur seberapa jauh hasilnya dari aslinya."""
    f = np.fft.rfftfreq(n, 1 / 24000)
    mel = lambda v: 2595 * np.log10(1 + v / 700)
    p = 700 * (10 ** (np.linspace(mel(60), mel(11000), m + 2) / 2595) - 1)
    B = np.clip(np.minimum((f - p[:-2, None]) / (p[1:-1] - p[:-2])[:, None], (p[2:, None] - f) / (p[2:] - p[1:-1])[:, None]), 0, None)
    S = np.array([np.abs(np.fft.rfft(y[i : i + n] * np.hanning(n))) for i in range(0, len(y) - n, h)])
    return np.log(np.maximum(S @ B.T, 1e-3))


acuan, jarak = logmel(x24), {}
for n, y in hasil.items():
    jarak[n] = float(np.abs(logmel(y) - acuan).mean())
    z = tepi(resample_poly(y, 2, 1)[: len(x)])
    tulis(n, z)
    print(f"{n}: jarak log-mel dari aslinya {jarak[n]:.3f}, puncak {np.abs(z).max():.2f}, keras {20 * np.log10(np.sqrt(np.mean(z**2) / np.mean(x**2))):.1f} dB terhadap aslinya")
assert jarak["satu"] > jarak["delapan"] > jarak["semua"]
D = dict(kode=kode.tolist(), kodeDiam=diam.tolist(), ukuranCodebook=M.config.codebook_size, framePerDetik=M.config.frame_rate, jarakLogMel={k: round(v, 4) for k, v in jarak.items()})
(INI / "data.js").write_text("// Dibuat contoh.py: nomor codebook kyutai/mimi (CC-BY-4.0) untuk suara/detik.wav, 32 codebook x 13 frame.\nwindow.DATA = " + json.dumps(D, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
print("data.js ditulis; frame pertama:", kode[:8, 0].tolist())
