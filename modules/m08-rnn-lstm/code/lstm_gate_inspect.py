"""lstm_gate_inspect.py — LSTM 2 unit berbobot rancangan tangan yang mengingat simbol pertama sampai tanda ']'.

[dijalankan] Python 3.12 + torch 2.16.0+cpu di .work/venv. Tidak ada training: bobot ditulis tangan (R08 §7.4).
  1. jejak gate i, f, g, o, cell state c, dan hidden state h per langkah untuk "AxByB]" (sama dengan lab-lstm-gate);
  2. paritas jejak manual vs nn.LSTM (float32 dan float64);
  3. uji acak: 20 sekuens per panjang pengecoh 0..300 (6.020 sekuens), pengecoh dari {A, B, x, y};
  4. kasus terburuk "A" lalu k × "B": di mana jawaban berhenti "A".

Token one-hot [A, B, x, y, ]]; unit 0 = m (memori), unit 1 = s (bendera "sudah mulai").
Aturan baca di ']': "A" bila h_m > 0,01, "B" bila h_m < -0,01, selain itu "tidak tahu".

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/lstm_gate_inspect.py
"""
import pathlib
import sys
import time

import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rng import Rng  # noqa: E402  (mulberry32, kembar IMG.rng di browser)

torch.set_num_threads(4)
TOK = ["A", "B", "x", "y", "]"]
K1, K2, K3, K4, KS, WIS = 8.0, 10.0, 5.0, 8.0, 8.0, -21.0


def make_lstm(dtype=torch.float64):
    m = nn.LSTM(5, 2, dtype=dtype)                   # unit 0 = memori m, unit 1 = bendera s
    Wih = torch.zeros(8, 5)
    Whh = torch.zeros(8, 2)
    b = torch.zeros(8)
    # baris: 0 i_m, 1 i_s, 2 f_m, 3 f_s, 4 g_m, 5 g_s, 6 o_m, 7 o_s  (urutan blok PyTorch i, f, g, o)
    b[0] = K1; Whh[0, 1] = WIS                       # i_m terbuka hanya bila bendera s masih 0
    b[1] = KS                                        # i_s selalu terbuka
    b[2] = K2                                        # f_m ~ 1: simpan memori
    b[3] = -KS                                       # f_s ~ 0: bendera ditulis ulang tiap langkah
    Wih[4, 0], Wih[4, 1] = K3, -K3                   # g_m: +1 untuk A, -1 untuk B, 0 untuk lainnya
    b[5] = KS                                        # g_s ~ +1
    Wih[6, 4], b[6] = 2 * K4, -K4                    # o_m terbuka hanya pada ']'
    b[7] = KS                                        # o_s selalu terbuka
    with torch.no_grad():
        m.weight_ih_l0.copy_(Wih)
        m.weight_hh_l0.copy_(Whh)
        m.bias_ih_l0.copy_(b)
        m.bias_hh_l0.zero_()
    return m


def onehot(seq, dtype):
    x = torch.zeros(len(seq), 1, 5, dtype=dtype)     # (L, N=1, 5), batch_first=False
    for t, s in enumerate(seq):
        x[t, 0, TOK.index(s)] = 1
    return x


def jejak(seq, dtype=torch.float64, cetak=True):
    """Hitung i, f, g, o, c, h per langkah dengan rumus dokumentasi (chunk(4) urutan i, f, g, o)."""
    m = make_lstm(dtype)
    W, U, bias = m.weight_ih_l0, m.weight_hh_l0, m.bias_ih_l0 + m.bias_hh_l0
    h = torch.zeros(2, dtype=dtype)
    c = torch.zeros(2, dtype=dtype)
    with torch.no_grad():
        for s in seq:
            x = torch.zeros(5, dtype=dtype)
            x[TOK.index(s)] = 1
            i, f, g, o = (W @ x + U @ h + bias).chunk(4)
            i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            c = f * c + i * g
            h = o * c.tanh()
            if cetak:
                print(s, " ".join(f"{nm} {[round(v, 5) for v in t.tolist()]}" for nm, t in zip("ifgoch", (i, f, g, o, c, h))))
    return h, c


def jawab(h_m, ambang=0.01):
    return "A" if h_m > ambang else "B" if h_m < -ambang else "tidak tahu"


def uji_acak(n_per_panjang=20, maks=300, seed=808, dtype=torch.float64):
    """Sekuens: simbol pertama A/B, lalu L pengecoh dari {A, B, x, y}, lalu ']'. Kembalikan (jumlah, salah, |h_m| minimum)."""
    r = Rng(seed)
    m = make_lstm(dtype)
    salah, n, margin = 0, 0, 1.0
    with torch.no_grad():
        for L in range(maks + 1):
            seqs = []
            for _ in range(n_per_panjang):                # urutan RNG: simbol pertama lalu L pengecoh
                first = "AB"[int(r.uniform() * 2)]
                seqs.append([first] + ["ABxy"[int(r.uniform() * 4)] for _ in range(L)] + ["]"])
            x = torch.cat([onehot(s, dtype) for s in seqs], dim=1)   # (L + 2, n_per_panjang, 5): satu batch per panjang
            _, (hn, _) = m(x)
            for b, s in enumerate(seqs):
                h_m = hn[0, b, 0].item()
                salah += jawab(h_m) != s[0]
                margin = min(margin, abs(h_m))
                n += 1
    return n, salah, margin


def kasus_terburuk(k, dtype=torch.float64):
    """'A' lalu k kali 'B' lalu ']' → h_m pada ']'."""
    with torch.no_grad():
        _, (hn, _) = make_lstm(dtype)(onehot(["A"] + ["B"] * k + ["]"], dtype))
    return hn[0, 0, 0].item()


if __name__ == "__main__":
    t0 = time.time()
    print("Jejak 'AxByB]' ([unit m, unit s]):")
    h, c = jejak(list("AxByB]"))
    for dt in (torch.float32, torch.float64):
        _, (hn, _) = make_lstm(dt)(onehot(list("AxByB]"), dt))
        hj, _ = jejak(list("AxByB]"), dt, cetak=False)
        print(f"jejak manual vs nn.LSTM ({str(dt)[6:]}): selisih maks {(hn[0, 0] - hj).abs().max().item():.1e}")
    for s in ["BAAA]", "A]", "B]", "x]"]:
        hs, _ = jejak(list(s), cetak=False)
        print(f"{s:6s} -> h_m = {hs[0].item():+.5f} -> {jawab(hs[0].item())}")
    n, salah, margin = uji_acak()
    print(f"uji acak: {n} sekuens (pengecoh 0..300), salah {salah}, |h_m| minimum {margin:.4f}")
    for k in [1000, 2000, 2735, 2736, 2764, 2765, 2794, 2795]:
        hm = kasus_terburuk(k)
        print(f"A + {k:4d} x B -> h_m = {hm:+.5f} -> {jawab(hm)}")
    print(f"waktu {time.time() - t0:.1f} s")
