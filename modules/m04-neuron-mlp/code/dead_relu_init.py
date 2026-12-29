"""dead_relu_init.py — berapa neuron ReLU yang sudah "mati" SEBELUM training? (M04)

Eksperimen forward saja (tanpa training, tanpa gradien):
  MLP 8 lapis x 256 neuron ReLU, input N(0, I) 256 dimensi, 2048 sampel, rata-rata 3 seed.
  "Mati" = keluaran ReLU nol untuk SEMUA 2048 input.
Bagian kedua: input 2D di kotak [-1, 1]^2 dengan nn.Linear(2, .) bawaan (Monte Carlo 1.000.000 neuron).
Jalankan:  python dead_relu_init.py   (±10 detik di CPU)
"""
import math

import torch
import torch.nn as nn

torch.set_num_threads(4)
L, D, N, SEEDS = 8, 256, 2048, (0, 1, 2)


@torch.no_grad()
def ukur(lapis, X):
    """Kembalikan fraksi mati per lapis, fraksi 'hampir mati' (aktif < 1% input) per lapis, dan RMS pre-activation."""
    h, mati, hampir, rms = X, [], [], []
    for W, b in lapis:
        z = h @ W.T + b                                       # pre-activation, (N, D)
        rms.append(z.pow(2).mean().sqrt().item())
        h = torch.relu(z)
        aktif = (h > 0).float().mean(0)                       # fraksi input yang mengaktifkan tiap neuron
        mati.append((aktif == 0).float().mean().item())
        hampir.append((aktif < 0.01).float().mean().item())
    return mati, hampir, rms


def lapis_normal(seed, var, bias):
    """W ~ N(0, var/fan_in) dari tarikan standar normal yang SAMA untuk semua var (seed tetap)."""
    g = torch.Generator().manual_seed(1000 + seed)
    gb = torch.Generator().manual_seed(2000 + seed)
    out = []
    for _ in range(L):
        W = torch.randn(D, D, generator=g) * math.sqrt(var / D)
        u = (torch.rand(D, generator=gb) * 2 - 1) / math.sqrt(D)  # U(-1/sqrt(fan_in), 1/sqrt(fan_in))
        out.append((W, u if bias else torch.zeros(D)))
    return out


def lapis_bawaan(seed):
    torch.manual_seed(seed)
    return [(m.weight.detach(), m.bias.detach()) for m in (nn.Linear(D, D) for _ in range(L))]


KONFIG = [
    ("N(0, 0,25/fan_in), b = 0", lambda s: lapis_normal(s, 0.25, False)),
    ("N(0, 1/fan_in), b = 0", lambda s: lapis_normal(s, 1.0, False)),
    ("He N(0, 2/fan_in), b = 0", lambda s: lapis_normal(s, 2.0, False)),
    ("N(0, 4/fan_in), b = 0", lambda s: lapis_normal(s, 4.0, False)),
    ("He + bias U(±1/sqrt(fan_in))", lambda s: lapis_normal(s, 2.0, True)),
    ("N(0, 0,25/fan_in) + bias U", lambda s: lapis_normal(s, 0.25, True)),
    ("bawaan nn.Linear", lapis_bawaan),
]

print(f"{'inisialisasi':30s} {'mati L4':>8s} {'mati L6':>8s} {'mati L8':>8s} {'<1% L8':>8s}   RMS z L1 -> L8")
himpunan = {}
for nama, buat in KONFIG:
    acc = []
    for s in SEEDS:
        X = torch.randn(N, D, generator=torch.Generator().manual_seed(s))
        lap = buat(s)
        acc.append(ukur(lap, X))
        if "b = 0" in nama and s == 0:                         # simpan neuron mati lapis 8 untuk dibandingkan
            with torch.no_grad():
                h = X
                for W, b in lap:
                    h = torch.relu(h @ W.T + b)
                himpunan[nama] = tuple((h > 0).float().mean(0).eq(0).nonzero().ravel().tolist())
    mati = [sum(a[0][k] for a in acc) / len(acc) for k in range(L)]
    hampir = sum(a[1][L - 1] for a in acc) / len(acc)
    rms1, rms8 = (sum(a[2][k] for a in acc) / len(acc) for k in (0, L - 1))
    print(f"{nama:30s} {mati[3]:8.2%} {mati[5]:8.2%} {mati[7]:8.2%} {hampir:8.1%}   {rms1:.3f} -> {rms8:.4f}")
print("bias nol: himpunan neuron mati lapis 8 (seed 0) identik untuk semua skala:", len(set(himpunan.values())) == 1)

# ---- input 2D di kotak [-1, 1]^2: neuron lapis pertama yang mati / selalu aktif di SELURUH kotak
torch.manual_seed(0)
M = 1_000_000
a = 1 / math.sqrt(2)                                          # bawaan nn.Linear(2, .): W, b ~ U(-1/sqrt(2), 1/sqrt(2))
w = (torch.rand(M, 2) * 2 - 1) * a
b = (torch.rand(M) * 2 - 1) * a
s = w.abs().sum(1)                                            # maks w.x di kotak = |w1| + |w2|
print(f"kotak 2D, nn.Linear(2, .) bawaan: mati {(b <= -s).float().mean().item():.4f}, selalu aktif {(b >= s).float().mean().item():.4f}, teori 1/12 = {1 / 12:.4f}")
