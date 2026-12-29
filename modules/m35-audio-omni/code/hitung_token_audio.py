"""hitung_token_audio.py — laju token, bitrate, dan biaya token audio (M35).

Jalankan dari folder modul (Windows):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\hitung_token_audio.py            # semua tabel
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\hitung_token_audio.py --latihan  # kunci Latihan 35.1

Tingkat verifikasi: [dijalankan] (pustaka standar saja, < 1 detik).
Sumber angka: paper SoundStream (arXiv 2107.03312), Moshi (arXiv 2410.00037), config resmi Hugging Face
(facebook/encodec_24khz, kyutai/mimi, descript/dac_44khz), dokumentasi harga OpenAI dan Google yang dibuka
riset R35 pada 24 Des 2026. Harga dan nama model berubah: cek ulang di dokumentasi resmi sebelum dipakai.
"""
from __future__ import annotations

import math
import sys

# nama: (sampling_rate_hz, hop_samples, n_codebook_dipakai, ukuran_codebook, sumber)
CODEC = {
    "SoundStream 6 kbps": (24000, 320, 8, 1024, "arXiv 2107.03312: M=320, S=75, Nq=8, N=1024"),
    "EnCodec 24 kHz 6 kbps": (24000, 320, 8, 1024, "config facebook/encodec_24khz"),
    "EnCodec 24 kHz 24 kbps": (24000, 320, 32, 1024, "target_bandwidths [1.5,3,6,12,24]"),
    "Mimi (Moshi, Q=8)": (24000, 1920, 8, 2048, "arXiv 2410.00037: Q=8, N=2048, 12.5 Hz"),
    "Mimi (Q=32)": (24000, 1920, 32, 2048, "MimiConfig default num_quantizers=32"),
    "DAC 44.1 kHz": (44100, 512, 9, 1024, "config descript/dac_44khz"),
}

TOKEN_PER_KATA = {"Inggris": 1.234, "Indonesia": 1.642}   # o200k_base, R06 §5.1
KATA_PER_MENIT = 150.0                                    # aturan praktis, bukan angka sumber

# Harga per 1 juta token, dinyatakan resmi pada 24 Des 2026 (developers.openai.com/api/docs/pricing.md)
HARGA_TANGGAL = "24 Des 2026"
HARGA = {
    "gpt-realtime-2.1": dict(audio_in=32.0, audio_out=64.0, teks_in=4.0, teks_out=24.0,
                             cached_audio=0.40, cached_teks=0.40),
    "gpt-realtime-2.1-mini": dict(audio_in=10.0, audio_out=20.0, teks_in=0.60, teks_out=2.40,
                                  cached_audio=0.30, cached_teks=0.06),
}
PER_MENIT = {"gpt-live-1.2": 0.05, "gpt-live-1.2 + video": 0.07, "gemini-live-duplex-1": 0.09}
GEMINI_LIVE_1 = dict(audio_in_per_1m=3.00, audio_out_per_1m=12.00, in_per_menit=0.005, out_per_menit=0.018)


def laju_frame(fs: float, hop: int) -> float:
    """Frame per detik f = fs / hop."""
    return fs / hop


def token_per_detik(f: float, q: int) -> float:
    """Token per detik bila semua codebook diratakan: f x Q."""
    return f * q


def bitrate_bps(f: float, q: int, k: int) -> float:
    """Bit per detik = f x Q x log2(K)."""
    return f * q * math.log2(k)


def token_durasi(f: float, q: int, durasi_s: float) -> int:
    """Frame terakhir yang terpotong tetap satu frame (dibulatkan ke atas)."""
    return math.ceil(f * durasi_s - 1e-9) * q


def token_teks_ucapan(durasi_s: float, kata_per_menit: float = KATA_PER_MENIT, token_per_kata: float = 1.234) -> float:
    """Token teks untuk isi ucapan yang sama: durasi x (kata/detik) x (token/kata)."""
    return durasi_s * kata_per_menit / 60.0 * token_per_kata


def biaya_realtime_openai(n_giliran, user_s, asisten_s, instruksi_teks, teks_asisten_per_giliran, harga, cache):
    """User 1 token/100 ms, asisten 1 token/50 ms; seluruh percakapan dikirim ulang tiap Response.
    cache=True: semua prefiks lama dianggap cache hit (kasus terbaik; dokumentasi: best-effort, tidak dijamin)."""
    u_tok, a_tok = round(user_s * 10), round(asisten_s * 20)
    tot = dict(in_audio=0, in_teks=0, in_audio_cached=0, in_teks_cached=0, out_audio=0, out_teks=0)
    riwayat_audio, riwayat_teks = 0, instruksi_teks
    for n in range(1, n_giliran + 1):
        if cache and n > 1:
            tot["in_audio_cached"] += riwayat_audio
            tot["in_teks_cached"] += riwayat_teks
            tot["in_audio"] += u_tok
        else:
            tot["in_audio"] += riwayat_audio + u_tok
            tot["in_teks"] += riwayat_teks
        tot["out_audio"] += a_tok
        tot["out_teks"] += teks_asisten_per_giliran
        riwayat_audio += u_tok + a_tok          # giliran ini masuk riwayat giliran berikutnya
        riwayat_teks += teks_asisten_per_giliran
    usd = (tot["in_audio"] * harga["audio_in"] + tot["in_teks"] * harga["teks_in"]
           + tot["in_audio_cached"] * harga["cached_audio"] + tot["in_teks_cached"] * harga["cached_teks"]
           + tot["out_audio"] * harga["audio_out"] + tot["out_teks"] * harga["teks_out"]) / 1e6
    tot["usd"] = round(usd, 4)
    return tot


def audio_input_per_giliran(n_giliran, user_s, asisten_s):
    """I_n audio = sum_{i<n}(10 u_i + 20 a_i) + 10 u_n untuk giliran seragam."""
    u_tok, a_tok = round(user_s * 10), round(asisten_s * 20)
    return [(n - 1) * (u_tok + a_tok) + u_tok for n in range(1, n_giliran + 1)]


def utama() -> None:
    for nama, (fs, hop, q, k, _src) in CODEC.items():
        f = laju_frame(fs, hop)
        print(f"{nama:24s} f={f:9.4f} Hz  token/s={token_per_detik(f, q):8.2f}  "
              f"bitrate={bitrate_bps(f, q, k):9.2f} bps  10 menit={token_durasi(f, q, 600):7d} token")
    print(f"SoundStream tanpa RVQ: satu VQ 80 bit/frame butuh 2**80 = {2 ** 80:.4e} entri; RVQ 8x1024 = {8 * 1024}")
    d = 600
    en = token_teks_ucapan(d, token_per_kata=TOKEN_PER_KATA["Inggris"])
    idn = token_teks_ucapan(d, token_per_kata=TOKEN_PER_KATA["Indonesia"])
    print(f"durasi {d:4d} s: Inggris 150 kpm x 1,234 = {en:8.2f} token; Indonesia 150 kpm x 1,642 (o200k) = {idn:8.2f} token; "
          f"Moshi 3-4 tok/s = {3 * d}-{4 * d}")
    print(f"rasio Mimi (60000) : teks = {60000 / idn:.2f}x (Indonesia), {60000 / en:.2f}x (Inggris); "
          f"EnCodec 6 kbps (360000) : teks = {360000 / idn:.1f}x / {360000 / en:.1f}x")

    h = HARGA["gpt-realtime-2.1"]
    print(f"harga gpt-realtime-2.1 per 1 juta token ({HARGA_TANGGAL}):", h)
    print("audio input per giliran (20 giliran, 12 s / 18 s):", audio_input_per_giliran(20, 12.0, 18.0)[:4], "...",
          audio_input_per_giliran(20, 12.0, 18.0)[-1])
    for cache in (False, True):
        print("cache" if cache else "tanpa cache", biaya_realtime_openai(20, 12.0, 18.0, 500, 63, h, cache))
    print("gpt-realtime-2.1-mini tanpa cache", biaya_realtime_openai(20, 12.0, 18.0, 500, 63, HARGA["gpt-realtime-2.1-mini"], False)["usd"])
    print("GPT-Live-1.2 audio 10 menit aktif: $", round(10 * PER_MENIT["gpt-live-1.2"], 4), "+ backend")
    print("Gemini Live Duplex 1, 10 menit audio: $", round(10 * PER_MENIT["gemini-live-duplex-1"], 4), "+ thinking token")
    g = GEMINI_LIVE_1
    print("Gemini Live 1 per menit audio (user 4 menit x 0,005 + model 6 menit x 0,018): $",
          round(4 * g["in_per_menit"] + 6 * g["out_per_menit"], 4))
    tin = g["in_per_menit"] / 60 / (g["audio_in_per_1m"] / 1e6)
    tout = g["out_per_menit"] / 60 / (g["audio_out_per_1m"] / 1e6)
    print(f"Laju token tersirat Gemini Live: input {tin:.2f} tok/s; output {tout:.1f} tok/s; dok. audio: 32 tok/s")
    teks10 = 3.5 * 600
    print(f"10 menit teks @3,5 tok/s = {teks10:.0f} token; token audio penagihan OpenAI = {10 * 240 + 20 * 360} "
          f"(pengguna 2.400 + asisten 7.200)")


def latihan() -> None:
    """Kunci Latihan 35.1: 6 menit, 12 giliran, pengguna 10 s, agen 20 s, instruksi 800 token, teks agen 70 token/giliran."""
    h = HARGA["gpt-realtime-2.1"]
    print("I_n audio:", audio_input_per_giliran(12, 10.0, 20.0))
    for cache in (False, True):
        print("cache" if cache else "tanpa cache", biaya_realtime_openai(12, 10.0, 20.0, 800, 70, h, cache))
    print("gpt-live-1.2 6 menit aktif: $", round(6 * PER_MENIT["gpt-live-1.2"], 4), "+ backend")
    print("gemini-live-duplex-1 6 menit: $", round(6 * PER_MENIT["gemini-live-duplex-1"], 4), "+ thinking token")


if __name__ == "__main__":
    latihan() if "--latihan" in sys.argv else utama()
