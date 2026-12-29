"""M36 · Masker attention satu Transformer untuk teks + gambar (varian b2: Transfusion, BAGEL).

[dijalankan] instan, NumPy saja.

Aturan (R36 §2.4):  boleh[i, j] = (j <= i) or (blok[i] == blok[j] and blok[i] adalah gambar)
  - token teks: kausal biasa (hanya melihat masa lalu);
  - patch di dalam SATU gambar: saling melihat dua arah (gambar didenoise utuh, bukan per token);
  - patch gambar tetap melihat semua teks sebelumnya (prompt).
Bandingkan dengan masker kausal penuh (Chameleon, Emu3): token gambar ke-k hanya melihat k-1 token sebelumnya.

Pemakaian:  python masker_transfusion.py
"""
from __future__ import annotations

import numpy as np

# urutan contoh: 3 token teks, pembatas awal gambar, 4 patch gambar, pembatas akhir, 1 token teks
TOKEN = ["t1", "t2", "t3", "<img>", "p1", "p2", "p3", "p4", "</img>", "t4"]
BLOK = np.array([-1, -1, -1, -1, 1, 1, 1, 1, -1, -1])   # -1 = bukan gambar; 1 = gambar pertama


def masker(blok: np.ndarray, dua_arah_gambar: bool = True) -> np.ndarray:
    n = len(blok)
    i = np.arange(n)[:, None]; j = np.arange(n)[None, :]
    kausal = j <= i
    if not dua_arah_gambar:
        return kausal
    sama_gambar = (blok[:, None] == blok[None, :]) & (blok[:, None] >= 0)
    return kausal | sama_gambar


def cetak(M: np.ndarray, K: np.ndarray) -> None:
    w = max(len(t) for t in TOKEN)
    print(" " * (w + 1) + " ".join(f"{t[:2]:>2}" for t in TOKEN))
    for r, t in enumerate(TOKEN):
        sel = []
        for c in range(len(TOKEN)):
            sel.append(" #" if K[r, c] else (" +" if M[r, c] else " ."))
        print(f"{t:>{w}} " + " ".join(s.strip().rjust(2) for s in sel))


if __name__ == "__main__":
    K = masker(BLOK, dua_arah_gambar=False)
    M = masker(BLOK, dua_arah_gambar=True)
    print("baris = query (yang melihat), kolom = key (yang dilihat)")
    print("#  = boleh di masker kausal   +  = tambahan dua arah di dalam gambar   .  = ditutup\n")
    cetak(M, K)
    print(f"\npasangan boleh: kausal {int(K.sum())}, Transfusion {int(M.sum())} (+{int(M.sum() - K.sum())} di dalam gambar)")
    print("p1 melihat:", [TOKEN[c] for c in np.flatnonzero(M[4])])
    print("t4 melihat:", [TOKEN[c] for c in np.flatnonzero(M[9])])
