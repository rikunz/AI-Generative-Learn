"""diskretisasi_aksi.py — aksi kontinu menjadi token dan kembali (modul M37, acuan Lab 37.2).

[dijalankan] Python 3.12 + numpy 2.5.5 (+ scipy 1.18.1 untuk ilustrasi DCT ala FAST; dilewati bila scipy tidak ada).
Bukan training: semua angka dihitung langsung dari rumus.

Isi:
  encode/decode          bin seragam gaya RT-1/RT-2 (B interval, decode ke pusat bin)
  openvla_roundtrip      meniru prismatic/vla/action_tokenizer.py (OpenVLA): 256 TEPI -> 255 interval
  tokens_per_second      D·f ; max_error = (hi - lo)/(2B)
  zoh_rmse               galat di ANTARA sampel bila aksi ditahan (zero-order hold), grid halus 1000 Hz
  dct_compress           DCT ortonormal + skala + bulatkan (langkah 2-3 FAST, tanpa BPE)

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\diskretisasi_aksi.py
"""
from __future__ import annotations

import math

import numpy as np


def encode(a, B: int, lo: float = -1.0, hi: float = 1.0):
    """Indeks bin 0..B-1. Nilai tepat di hi masuk bin terakhir (np.minimum), nilai di luar rentang dijepit."""
    a = np.clip(a, lo, hi)
    d = (hi - lo) / B
    return np.minimum(np.floor((a - lo) / d).astype(int), B - 1)


def decode(idx, B: int, lo: float = -1.0, hi: float = 1.0):
    """Pusat bin: lo + (i + 1/2)·Δ."""
    d = (hi - lo) / B
    return lo + (idx + 0.5) * d


def openvla_roundtrip(a, n_bins: int = 256, lo: float = -1.0, hi: float = 1.0):
    """Meniru tokenizer aksi OpenVLA: np.linspace memberi n_bins TEPI, jadi hanya n_bins - 1 pusat."""
    bins = np.linspace(lo, hi, n_bins)
    centers = (bins[:-1] + bins[1:]) / 2.0                 # 255 pusat
    dig = np.digitize(np.clip(a, lo, hi), bins)            # 1..256
    return centers[np.clip(dig - 1, 0, centers.shape[0] - 1)]


def tokens_per_second(D: int, f: float) -> float:
    return D * f


def max_error(B: int, lo: float = -1.0, hi: float = 1.0) -> float:
    return (hi - lo) / (2 * B)


def signal(t):
    """Lintasan uji Lab 37.2 (satu dimensi, selalu di dalam [-1, 1])."""
    return 0.6 * np.sin(2 * np.pi * 0.5 * t) + 0.3 * np.sin(2 * np.pi * 1.3 * t + 0.7)


def zoh_rmse(sig, f: float, B: int, T: float = 2.0, fine: int = 1000) -> float:
    """RMSE pada grid halus: tiap saat memakai sampel terakhir yang sudah dikirim (zero-order hold)."""
    tf = np.arange(0, T, 1.0 / fine)
    ts = np.floor(tf * f) / f
    return float(np.sqrt(np.mean((decode(encode(sig(ts), B), B) - sig(tf)) ** 2)))


def dct_compress(chunk, scale: float = 10.0):
    """Langkah DCT + skala + bulatkan dari FAST pada satu dimensi. None bila scipy tidak terpasang."""
    try:
        from scipy.fft import dct, idct
    except ImportError:
        return None
    C = dct(chunk, norm="ortho")
    Cq = np.round(C * scale)
    rec = idct(Cq / scale, norm="ortho")
    return Cq, rec


def main() -> None:
    xs = [-1.0, -0.3, 0.0, 0.26, 0.999, 1.0]
    print("titik uji B=8 (a, bin, decode):", [(x, int(encode(x, 8)), float(decode(encode(x, 8), 8))) for x in xs])
    print("galat maks teori (hi-lo)/(2B):", {B: max_error(B) for B in [4, 16, 64, 256]})
    print(" f(Hz)   N    B     RMSE   galat_maks   batas   token/detik(D=7)  bit/detik(D=7)")
    for f in [5, 10, 20, 50]:
        t = np.arange(0, 2.0, 1.0 / f)
        a = signal(t)
        for B in [4, 16, 64, 256]:
            e = np.abs(decode(encode(a, B), B) - a)
            print(f"{f:5d} {len(t):4d} {B:4d}  {np.sqrt(np.mean(e ** 2)):.6f}   {e.max():.6f}   {1 / B:.6f}"
                  f"   {tokens_per_second(7, f):6.0f}           {tokens_per_second(7, f) * math.log2(B):6.0f}")
    print("Tabel I FAST, token naif = D*f*1 s:", {"BridgeV2": 7 * 5, "DROID": 7 * 15, "Bussing": 7 * 20, "Shirt Fold": 14 * 50},
          "| rasio terhadap FAST:", [round(n / k, 2) for n, k in [(35, 20), (105, 29), (140, 28), (700, 53)]])
    x = np.array([-1.0, -0.5, 0.0, 0.3, 0.9999, 1.0])
    print("OpenVLA roundtrip:", openvla_roundtrip(x).round(6).tolist())
    grid = np.linspace(-1, 1, 200001)
    print("OpenVLA galat maks empiris:", float(np.abs(openvla_roundtrip(grid) - grid).max()), "| 1/255 =", 1 / 255)
    print("ZOH B=64, sinyal uji:", {f: round(zoh_rmse(signal, f, 64), 4) for f in [5, 10, 20, 50, 100]})
    s3 = lambda t: 0.8 * np.sin(2 * np.pi * 3.0 * t)       # noqa: E731  gerakan lebih cepat
    print("ZOH B=64, sinus 3 Hz amp 0,8:", {f: round(zoh_rmse(s3, f, 64), 4) for f in [5, 10, 20, 50, 100]})
    res = dct_compress(signal(np.arange(50) / 50))
    if res is None:
        print("scipy tidak terpasang: bagian DCT dilewati")
    else:
        Cq, rec = res
        a = signal(np.arange(50) / 50)
        print("DCT ortonormal, skala 10: koefisien bukan nol", int(np.count_nonzero(Cq)), "dari 50;",
              "RMSE rekonstruksi", round(float(np.sqrt(np.mean((rec - a) ** 2))), 6),
              "| 10 koefisien pertama:", Cq[:10].astype(int).tolist())


if __name__ == "__main__":
    main()
