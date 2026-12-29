"""M36 · Kalkulator token dan FLOP video (rumus lab-anggaran-video).

[dijalankan] instan, aritmetika murni.

Rumus (VAE video causal: frame pertama dikodekan sendiri, jadi jumlah frame sah = rt*k + 1):
  F0 = round(detik * fps)
  F  = rt * ceil((F0 - 1) / rt) + 1          (bila rt > 1; selain itu F = F0)
  T  = (F - 1) / rt + 1                       frame laten
  h, w = H // (rs * p), W // (rs * p)         token per frame laten
  N  = T * h * w                              token ruang-waktu
Mode AR diskret (gaya Emu3, non-causal): F = F0, T = ceil(F / rt).
Biaya per lapis Transformer: attention penuh = 4 N^2 d; linear (Q, K, V, O + FFN 4x) = 24 N d^2.

Pemakaian:
  python hitung_token_video.py --detik 5 --fps 24 --res 720x1280 --rs 8 --rt 4 --p 2 --d 5120
  python hitung_token_video.py --preset wan21 | ltx2 | emu3
  python hitung_token_video.py --tabel        # tabel acuan halaman M36 (R36 §4.3)
"""
from __future__ import annotations

import argparse
import math


def video(detik, fps, H, W, rs, rt, p=1, causal=True, d=None, langkah=50, cfg=2):
    F = int(round(detik * fps))
    if causal:                          # VAE causal: F berbentuk rt*k + 1
        F = rt * math.ceil((F - 1) / rt) + 1 if rt > 1 else F
        T = (F - 1) // rt + 1
    else:                               # kelompok rt frame -> 1 frame laten (gaya Emu3)
        T = math.ceil(F / rt)
    h, w = H // (rs * p), W // (rs * p)
    N = T * h * w
    o = dict(frame=F, T_laten=T, h=h, w=w, token=N, langkah_diffusion=langkah * cfg, langkah_AR=N)
    if d:
        o["attn_flop_per_lapis"] = 4 * N * N * d
        o["linear_flop_per_lapis_ffn4"] = 2 * (4 * N * d * d + 2 * N * d * 4 * d)   # = 24 N d^2
        o["porsi_attention"] = o["attn_flop_per_lapis"] / (o["attn_flop_per_lapis"] + o["linear_flop_per_lapis_ffn4"])
    o["relatif_gambar_1024"] = (N / 4096) ** 2      # attention relatif gambar 1024^2 (f8 + patch 2 = 4.096 token)
    return o


PRESET = {
    # 5 s @ 16 fps -> 80 frame -> dibulatkan ke 4k+1 = 81 frame, persis konfigurasi Wan 2.1 (81 frame, sample_fps 16)
    "wan21": dict(detik=5, fps=16, H=720, W=1280, rs=8, rt=4, p=2, d=5120),
    "ltx2": dict(detik=5, fps=24, H=512, W=768, rs=32, rt=8, p=1, d=4096),
    "emu3": dict(detik=5, fps=24, H=512, W=512, rs=8, rt=4, p=1, causal=False),
}

TABEL = [
    ("Wan 2.1 720p, 81 f @16 fps, rs8 p2 rt4", dict(detik=81 / 16, fps=16, H=720, W=1280, rs=8, rt=4, p=2, d=5120)),
    ("Wan 2.1 480x832, 81 f", dict(detik=81 / 16, fps=16, H=480, W=832, rs=8, rt=4, p=2, d=5120)),
    ("5 s @24 fps 720p, rs8 p2 rt4", dict(detik=5, fps=24, H=720, W=1280, rs=8, rt=4, p=2, d=5120)),
    ("5 s @24 fps 720p, rs8 p2 rt1", dict(detik=5, fps=24, H=720, W=1280, rs=8, rt=1, p=2, d=5120)),
    ("5 s @24 fps 720p, rs16 p1 rt4", dict(detik=5, fps=24, H=720, W=1280, rs=16, rt=4, p=1, d=2048)),
    ("5 s @24 fps 512x768, rs32 p1 rt8 (gaya LTX-2)", dict(detik=5, fps=24, H=512, W=768, rs=32, rt=8, p=1, d=4096)),
    ("5 s @24 fps 512x512, rs8 rt4 diskret (Emu3)", dict(detik=5, fps=24, H=512, W=512, rs=8, rt=4, p=1, causal=False)),
]


def cetak(o: dict) -> None:
    print(f"frame {o['frame']}, frame laten T = {o['T_laten']}, grid {o['h']} x {o['w']}, token N = {o['token']}")
    if "attn_flop_per_lapis" in o:
        print(f"attention/lapis = {o['attn_flop_per_lapis']:.6g} FLOP, linear/lapis = {o['linear_flop_per_lapis_ffn4']:.6g} FLOP, "
              f"porsi attention = {o['porsi_attention']:.4f}")
    print(f"attention relatif gambar 1024^2: {o['relatif_gambar_1024']:.2f}x")
    print(f"langkah berurutan: diffusion {o['langkah_diffusion']} (S 50 x CFG 2), AR diskret {o['langkah_AR']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="token dan FLOP video")
    ap.add_argument("--detik", type=float, default=5); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--res", default="720x1280", help="HxW"); ap.add_argument("--rs", type=int, default=8)
    ap.add_argument("--rt", type=int, default=4); ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--d", type=int, default=5120); ap.add_argument("--ar", action="store_true", help="mode AR diskret (non-causal)")
    ap.add_argument("--preset", choices=list(PRESET)); ap.add_argument("--tabel", action="store_true")
    a = ap.parse_args()
    if a.tabel:
        print(f"{'konfigurasi':<46} {'frame':>5} {'T':>4} {'h':>3} {'w':>3} {'token':>7}  attn FLOP/lapis (d)")
        for nama, kw in TABEL:
            o = video(**kw)
            at = f"{o['attn_flop_per_lapis']:.4e} ({kw['d']})" if "attn_flop_per_lapis" in o else f"- ({o['langkah_AR']} langkah AR)"
            print(f"{nama:<46} {o['frame']:>5} {o['T_laten']:>4} {o['h']:>3} {o['w']:>3} {o['token']:>7}  {at}")
        return
    if a.preset:
        kw = PRESET[a.preset]; print("preset", a.preset, kw)
    else:
        H, W = map(int, a.res.lower().split("x"))
        kw = dict(detik=a.detik, fps=a.fps, H=H, W=W, rs=a.rs, rt=a.rt, p=a.p, d=None if a.ar else a.d, causal=not a.ar)
    cetak(video(**kw))


if __name__ == "__main__":
    main()
