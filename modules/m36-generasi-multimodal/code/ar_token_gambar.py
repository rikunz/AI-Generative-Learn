"""M36 · Menggambar token demi token: model n-gram atas token gambar.

[dijalankan] CPU, < 2 detik untuk --statistik. Tidak ada training neural: model hanya tabel
hitungan konteks -> token (hitungan non-neural, diizinkan CURRICULUM §5).

Dunia mainan: gambar 8x8 token dengan kosakata 6 token
  0 langit '.', 1 matahari 'o', 2 awan '~', 3 rumput '"', 4 dinding '#', 5 atap '^'
Dataset 200 adegan dari Rng(36). Model menebak token berikutnya dalam URUTAN RASTER
(baris demi baris, kiri ke kanan), persis seperti LLM menebak token teks berikutnya.

Pemakaian:
  python ar_token_gambar.py                        # mode 2d, T = 1, seed 7
  python ar_token_gambar.py --mode bigram
  python ar_token_gambar.py --mode 2d_baris --T 0.5 --seed 3
  python ar_token_gambar.py --statistik            # 100 sampel x 5 mode x 3 temperature

Mode konteks: bigram, trigram, 9gram (n-1 token raster sebelumnya), 2d = (atas, kiri),
2d_baris = (nomor baris, atas, kiri). RNG = llm_mini.rng.Rng, identik dengan lab-ar-gambar.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

LANGIT, MATAHARI, AWAN, RUMPUT, DINDING, ATAP = range(6)
NAMA = ["langit", "matahari", "awan", "rumput", "dinding", "atap"]
SIMBOL = ".o~\"#^"
G = 8          # grid 8 x 8 = 64 token
NOL = 6        # token konteks "kosong" (di luar gambar)
MODE = {"bigram": ("raster", 2), "trigram": ("raster", 3), "9gram": ("raster", 9),
        "2d": ("2d", 2), "2d_baris": ("2db", 2)}


def adegan(r: Rng) -> list[list[int]]:
    """Satu adegan 8x8. Urutan pemanggilan RNG TETAP: sx, sy, cx, cy, lebar, hx selalu diambil,
    walau objeknya tidak muncul (kalau tidak, dataset bergeser dari vektor uji)."""
    g = [[LANGIT] * G for _ in range(G)]
    h = 4 + r.int(0, 2)                                   # horizon di baris 4..6
    for y in range(h, G):
        for x in range(G):
            g[y][x] = RUMPUT
    ada_matahari = r.uniform() < 0.7; sx = r.int(0, 7); sy = r.int(0, 1)
    if ada_matahari:
        g[sy][sx] = MATAHARI
    ada_awan = r.uniform() < 0.5; cx = r.int(0, 6); cy = r.int(1, 2)
    if ada_awan:
        for x in (cx, cx + 1):
            if g[cy][x] == LANGIT:
                g[cy][x] = AWAN
    ada_rumah = r.uniform() < 0.8; lebar = 2 + r.int(0, 1); hx = r.int(0, G - lebar)
    if ada_rumah:
        for x in range(hx, hx + lebar):
            g[h - 3][x] = ATAP; g[h - 2][x] = DINDING; g[h - 1][x] = DINDING
    return g


def dataset(n: int = 200, seed: int = 36) -> list[list[int]]:
    """n adegan dari SATU Rng(seed) yang dipakai berurutan; tiap adegan diratakan raster (64 token)."""
    r = Rng(seed)
    return [sum(adegan(r), []) for _ in range(n)]


def konteks(gf: list[int], i: int, mode: str, n: int) -> tuple:
    """Konteks untuk posisi i (raster). 2d: (atas, kiri); 2db: (baris, atas, kiri); raster: n-1 token sebelumnya."""
    y, x = divmod(i, G)
    if mode in ("2d", "2db"):
        atas = gf[i - G] if y > 0 else NOL        # tetangga atas = G langkah ke belakang
        kiri = gf[i - 1] if x > 0 else NOL
        return (atas, kiri) if mode == "2d" else (y, atas, kiri)
    return tuple(gf[i - k] if i - k >= 0 else NOL for k in range(n - 1, 0, -1))


def latih(data: list[list[int]], mode: str, n: int) -> dict:
    """Tabel hitungan konteks -> vektor hitungan 6 token."""
    tab: dict = {}
    for gf in data:
        for i in range(G * G):
            tab.setdefault(konteks(gf, i, mode, n), np.zeros(6))[gf[i]] += 1
    return tab


def dist(tab: dict, c: tuple, alpha: float = 0.05, T: float = 1.0) -> np.ndarray:
    """Add-alpha atas 6 token, lalu temperature p_T ~ p^(1/T). Konteks baru -> seragam 1/6."""
    cnt = tab.get(c, np.zeros(6))
    p = (cnt + alpha) / (cnt.sum() + 6 * alpha)
    if T != 1.0:
        q = p ** (1.0 / T); p = q / q.sum()
    return p


def pick(p: np.ndarray, u: float) -> int:
    """Aturan pemilihan kursus (sama dengan LM.sample.pick): indeks pertama dengan kumulatif > u*S."""
    S = p.sum(); c = 0.0
    for i, v in enumerate(p):
        c += v
        if c > u * S:
            return i
    return len(p) - 1


def sampel(tab: dict, mode: str, n: int, T: float, r: Rng, alpha: float = 0.05):
    """64 langkah raster, tepat satu uniform per token. Return (token, log p total)."""
    g = [0] * (G * G); lp = 0.0
    for i in range(G * G):
        p = dist(tab, konteks(g, i, mode, n), alpha, T)
        k = pick(p, r.uniform()); g[i] = k; lp += math.log(p[k])
    return g, lp


def sah(g: list[int]) -> bool:
    """Aturan dunia: rumput tiap kolom satu blok sampai bawah dengan horizon sama di semua kolom;
    dinding hanya tepat di atas dinding/rumput; atap hanya tepat di atas dinding."""
    M = [g[i * G:(i + 1) * G] for i in range(G)]
    hs = set()
    for x in range(G):
        ys = [y for y in range(G) if M[y][x] == RUMPUT]
        if not ys or ys != list(range(ys[0], G)):
            return False
        hs.add(ys[0])
    if len(hs) != 1:
        return False
    for y in range(G):
        for x in range(G):
            t = M[y][x]
            if t == DINDING and (y + 1 >= G or M[y + 1][x] not in (DINDING, RUMPUT)):
                return False
            if t == ATAP and (y + 1 >= G or M[y + 1][x] != DINDING):
                return False
    return True


def ascii_grid(g: list[int]) -> str:
    return "\n".join(" ".join(SIMBOL[t] for t in g[y * G:(y + 1) * G]) for y in range(G))


def main() -> None:
    ap = argparse.ArgumentParser(description="n-gram atas token gambar 8x8")
    ap.add_argument("--mode", default="2d", choices=list(MODE))
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--statistik", action="store_true")
    a = ap.parse_args()

    data = dataset()
    hit = np.bincount(np.array(data).ravel(), minlength=6)
    print("hitung token:", ", ".join(f"{NAMA[k]} {hit[k]}" for k in range(6)),
          f"(total {hit.sum()}); adegan sah {sum(sah(g) for g in data)}/{len(data)}")
    tabs = {m: latih(data, *MODE[m]) for m in MODE}
    print("konteks unik:", ", ".join(f"{m} {len(tabs[m])}" for m in MODE))

    if a.statistik:
        print(f"{'mode':<10}" + "".join(f"   T={T:<4} sah/unik" for T in (0.5, 1.0, 1.5)))
        for m in MODE:
            row = f"{m:<10}"
            for T in (0.5, 1.0, 1.5):
                ok = 0; unik = set()
                for s in range(100):                      # 100 sampel, seed 1000..1099
                    g, _ = sampel(tabs[m], *MODE[m], T, Rng(1000 + s))
                    ok += sah(g); unik.add(tuple(g))
                row += f"   {ok:>3} / {len(unik):<9}"
            print(row)
        return

    g, lp = sampel(tabs[a.mode], *MODE[a.mode], a.T, Rng(a.seed))
    print(f"\nmode {a.mode}, T = {a.T}, seed {a.seed}: log p = {lp:.6f}, sah = {sah(g)}")
    print("16 token awal:", g[:16])
    print(ascii_grid(g))


if __name__ == "__main__":
    main()
