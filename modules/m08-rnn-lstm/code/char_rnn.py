"""char_rnn.py — char-RNN: GRU tingkat karakter yang belajar menulis teks UU No. 28/2014, lalu di-sample bertemperatur.

[smoke] Python 3.12 + torch 2.16.0+cpu di .work/venv. Model mainan 16.464 parameter (GRU 48 unit + Linear).
Mode --smoke = 200 langkah (±5–15 detik): bit per karakter validasi harus turun dari ≈ log2 48 = 5,585 ke < 3,0.
Run 1.000 langkah ditulis lengkap tetapi TIDAK dijalankan builder (kebijakan kursus: tanpa training di luar smoke);
lab-char-rnn melatih konfigurasi yang sama di browser pembaca, dan rekaman PyTorch R08 dicatat di riset §2.7.

Teks: aset teks-uu28-2014 (dibuat M03; tidak ada hak cipta atas peraturan perundang-undangan, Pasal 42 UU 28/2014).
Praproses sama dengan R08: huruf kecil, '\\n' → spasi, '"' → '”'  → 48 karakter. 90% awal latih, 10% akhir validasi.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/char_rnn.py --smoke
    ../../.work/venv/Scripts/python.exe code/char_rnn.py --steps 1000      (tidak dijalankan builder)
    ../../.work/venv/Scripts/python.exe code/char_rnn.py --text teks_lain.txt --smoke
"""
import argparse
import json
import math
import pathlib
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rng import Rng  # noqa: E402

torch.set_num_threads(4)
ASET = ROOT / "assets" / "models" / "teks-uu28-2014.js"


def muat_teks(path=None):
    if path:
        return pathlib.Path(path).read_text(encoding="utf-8")
    if not ASET.exists():
        sys.exit(f"Aset {ASET} belum ada. Aset ini dibuat modul M03; pakai --text PATH untuk teks lain.")
    js = ASET.read_text(encoding="utf-8")
    m = re.search(r'^\s*text:\s*(".*")\s*$', js, re.M)          # baris `text: "…"` berisi string JSON
    return json.loads(m.group(1))


class CharGRU(nn.Module):
    def __init__(self, V, H):
        super().__init__()
        self.V = V
        self.gru = nn.GRU(V, H, batch_first=True)
        self.out = nn.Linear(H, V)

    def forward(self, idx, h=None):            # idx: (B, T) indeks karakter
        o, h = self.gru(F.one_hot(idx, self.V).float(), h)
        return self.out(o), h, o               # logit (B, T, V), state (1, B, H), aktivasi (B, T, H)


@torch.no_grad()
def sample(model, chars, stoi, n, temp, prime="pasal ", seed=1):
    """Bangkitkan n karakter: token hasil sampling dimasukkan kembali sebagai input (bukan teacher forcing)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor([[stoi[c] for c in prime]])
    h, out = None, prime
    for _ in range(n):
        logits, h, _ = model(x, h)
        p = F.softmax(logits[0, -1] / temp, -1)
        nx = torch.multinomial(p, 1, generator=g).item()
        out += chars[nx]
        x = torch.tensor([[nx]])
    return out


@torch.no_grad()
def val_bpc(model, val, T=256):
    """Bit per karakter validasi: potongan T karakter, state diteruskan antar potongan."""
    tot, n, h = 0.0, 0, None
    for i in range(0, len(val) - 1 - T, T):
        logits, h, _ = model(val[i:i + T][None], h)
        tot += F.cross_entropy(logits[0], val[i + 1:i + T + 1], reduction="sum").item()
        n += T
    return tot / n / math.log(2)


def train(data, ntr, V, H=48, B=8, T=32, lr=0.01, steps=1000, seed=8, ckpts=(0, 100, 200, 400, 600, 1000), chars=None, stoi=None):
    torch.manual_seed(seed)
    model = CharGRU(V, H)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rb = Rng(seed)                              # awal potongan dari mulberry32, sama dengan lab di browser
    train_d, val = data[:ntr], data[ntr:]
    rekaman = []
    for st in range(steps + 1):
        if st in ckpts or st == steps:
            rekaman.append((st, val_bpc(model, val), sample(model, chars, stoi, 100, 0.8)))
            print(f"langkah {st:4d}: validasi {rekaman[-1][1]:.3f} bit/karakter | {rekaman[-1][2][:80]!r}", flush=True)
        if st == steps:
            break
        starts = [math.floor(rb.uniform() * (ntr - T - 1)) for _ in range(B)]
        x = torch.stack([train_d[s:s + T] for s in starts])          # (B, T)
        y = torch.stack([train_d[s + 1:s + T + 1] for s in starts])  # target = karakter berikutnya (teacher forcing)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st == 0:
            print(f"loss latih awal {loss.item():.4f} (ln {V} = {math.log(V):.4f})")
    return model, rekaman


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="200 langkah, pemeriksaan sehat")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--text", default=None)
    a = ap.parse_args()
    t0 = time.time()
    teks = muat_teks(a.text).lower().replace("\n", " ").replace('"', "”")
    chars = sorted(set(teks))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in teks])
    ntr = int(0.9 * len(data))
    print(f"{len(teks):,} karakter, V = {V}, latih {ntr:,}, validasi {len(data) - ntr:,}")
    steps = 200 if a.smoke else a.steps
    model, rek = train(data, ntr, V, steps=steps, chars=chars, stoi=stoi, ckpts=(0, 100, 200) if a.smoke else (0, 100, 200, 400, 600, 1000))
    print(f"parameter {sum(p.numel() for p in model.parameters()):,}")
    if a.smoke:
        assert abs(rek[0][1] - math.log2(V)) < 0.2, "bpc awal harus ≈ log2 V"
        assert rek[-1][1] < 3.0, "bpc validasi harus < 3,0 sesudah 200 langkah"
        print("smoke OK")
    print(f"waktu {time.time() - t0:.1f} s")
