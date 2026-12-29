"""M36 · Token diskret vs kepala diffusion pada data 2D kontinu (prototipe lab-kepala-diffusion).

[dijalankan] CPU, ±3-6 detik (bagian energy distance paling lama). Tidak ada jaringan yang dilatih:
"kepala diffusion" di sini memakai velocity/score EKSAK dari Gaussian mixture, jadi yang diukur
murni efek jumlah langkah, bukan mutu training.

Data: 8 Gaussian isotropik di lingkaran radius 1,5, simpangan baku s = 0,09, bobot 1/8
(= GEN.preset('gauss8') di assets/js/lib/gen.js).

(A) Diskret: grid B x B di [-2, 2]^2, titik diganti pusat selnya. Galat dihitung eksak lewat
    momen parsial Gaussian, bukan Monte Carlo.
(B) Kepala flow: x_t = (1 - t) x0 + t eps, velocity eksak v = E[eps - x0 | x_t], Euler dari t = 1 ke 0.
    DDIM (eta = 0) dengan schedule linear 1.000 langkah dan timestep "trailing" juga disediakan.

Pemakaian:
  python kepala_diffusion_mainan.py            # semua tabel
  python kepala_diffusion_mainan.py --cepat    # tanpa energy distance
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

MU = np.array([[1.5 * math.cos(k * 2 * math.pi / 8), 1.5 * math.sin(k * 2 * math.pi / 8)] for k in range(8)])
S_ = 0.09
W_ = np.full(8, 1 / 8)
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))          # CDF normal baku
phi = lambda z: math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)   # PDF normal baku


# ------------------------------------------------------------------ (A) kuantisasi grid
def tepi(B: int):
    """Batas sel grid B di [-2, 2]; sel paling tepi diperpanjang ke +-tak hingga."""
    e = [-2 + 4 * i / B for i in range(B + 1)]
    lo = [-math.inf] + e[1:-1]; hi = e[1:-1] + [math.inf]
    pusat = [(e[i] + e[i + 1]) / 2 for i in range(B)]
    return lo, hi, pusat


def momen(a: float, b: float, mu: float, s: float, c: float):
    """( integral_a^b (x - c)^2 N(x; mu, s^2) dx ,  integral_a^b N(x; mu, s^2) dx ).
    Dengan z = (x - mu)/s dan m = mu - c:  (sz + m)^2 phi(z) terintegrasi menjadi
    s^2 [Phi - z phi] + 2 s m [-phi] + m^2 [Phi], dievaluasi di kedua batas (z phi -> 0 di +-inf)."""
    al = -math.inf if a == -math.inf else (a - mu) / s
    be = math.inf if b == math.inf else (b - mu) / s
    m = mu - c
    F = lambda z: (1.0, 0.0) if z == math.inf else ((0.0, 0.0) if z == -math.inf else (Phi(z), phi(z)))
    (Pb, pb), (Pa, pa) = F(be), F(al)
    zb = 0.0 if math.isinf(be) else be * pb
    za = 0.0 if math.isinf(al) else al * pa
    I2 = (Pb - zb) - (Pa - za); I1 = -(pb - pa); I0 = Pb - Pa
    return s * s * I2 + 2 * s * m * I1 + m * m * I0, I0


def kuantisasi(B: int):
    """Galat kuadrat rata-rata per titik 2D (eksak), peluang tiap sel, entropi kelas (bit)."""
    lo, hi, pusat = tepi(B)
    galat = 0.0; P = np.zeros(B * B)
    for k in range(8):
        ex = ey = 0.0; px = []; py = []
        for i in range(B):
            e, m = momen(lo[i], hi[i], MU[k, 0], S_, pusat[i]); ex += e; px.append(m)
            e, m = momen(lo[i], hi[i], MU[k, 1], S_, pusat[i]); ey += e; py.append(m)
        galat += W_[k] * (ex + ey)
        for iy in range(B):
            for ix in range(B):
                P[iy * B + ix] += W_[k] * px[ix] * py[iy]
    H = float(-(P[P > 0] * np.log2(P[P > 0])).sum())
    return galat, P, H


# ------------------------------------------------------------------ (B) velocity eksak + sampler
def x0_post(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """E[x0 | x_t = x] untuk x_t = a x0 + b eps (identik gmm.x0 di gen.js)."""
    v = a * a * S_ * S_ + b * b
    lr = np.log(W_) - np.log(2 * math.pi * v) - ((x[0] - a * MU[:, 0]) ** 2 + (x[1] - a * MU[:, 1]) ** 2) / (2 * v)
    r = np.exp(lr - lr.max()); r /= r.sum()
    return (r[:, None] * (MU + (a * S_ * S_ / v) * (x[None, :] - a * MU))).sum(0)


def vel(x: np.ndarray, t: float) -> np.ndarray:
    """Velocity eksak flow matching linear: E[eps - x0 | x_t]. Di t = 1: x - E[x0]."""
    a, b = 1 - t, t
    if b < 1e-6:
        return -x
    x0 = x0_post(x, a, b)
    return (x - a * x0) / b - x0


def flow_euler(x, steps: int) -> np.ndarray:
    """ODE Euler dari t = 1 (derau) ke t = 0 (data), langkah seragam (GEN.flow shift 1)."""
    x = np.array(x, float)
    for i in range(steps):
        t = 1 - i / steps; u = 1 - (i + 1) / steps
        x = x + (u - t) * vel(x, t)
    return x


T_ = 1000
_betas = np.array([1e-4 + (0.02 - 1e-4) * i / (T_ - 1) for i in range(T_)])
ACP = np.cumprod(1 - _betas)                         # alfa-bar schedule linear DDPM


def ts_trailing(n: int) -> list[int]:
    r = T_ / n
    return [round(T_ - i * r) - 1 for i in range(n)]


def ddim(x, n: int) -> np.ndarray:
    """DDIM eta = 0 dengan prediksi eksak (GEN.diffuse method 'ddim')."""
    x = np.array(x, float); ts = ts_trailing(n)
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < n else -1
        A = ACP[t]; P = 1.0 if tp < 0 else ACP[tp]
        a, b = math.sqrt(A), math.sqrt(1 - A)
        x0 = x0_post(x, a, b); eps = (x - a * x0) / b
        x = math.sqrt(P) * x0 + math.sqrt(1 - P) * eps
    return x


def gmm_sample(n: int, r: Rng) -> np.ndarray:
    """Sampel data (prosedur gmm.sample di gen.js): pilih komponen, lalu dua normal."""
    X = np.zeros((n, 2))
    for i in range(n):
        u = r.uniform(); k = 7
        for j in range(8):
            u -= W_[j]
            if u <= 0:
                k = j; break
        X[i, 0] = MU[k, 0] + S_ * r.normal(); X[i, 1] = MU[k, 1] + S_ * r.normal()
    return X


def energy(A: np.ndarray, B: np.ndarray) -> float:
    """Akar energy distance antara dua himpunan titik (GEN.energy)."""
    m = lambda P, Q: np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(2)).mean()
    return math.sqrt(max(0.0, 2 * m(A, B) - m(A, A) - m(B, B)))


def pick(p: np.ndarray, u: float) -> int:
    S = p.sum(); c = 0.0
    for i, v in enumerate(p):
        c += v
        if c > u * S:
            return i
    return len(p) - 1


def main() -> None:
    ap = argparse.ArgumentParser(description="diskret vs kepala diffusion (eksak)")
    ap.add_argument("--cepat", action="store_true", help="lewati energy distance")
    a = ap.parse_args()

    print("(A) kuantisasi grid B x B di [-2,2]^2")
    print(f"{'B':>3} {'K':>5} {'bit':>4} {'delta':>7} {'galat eksak':>12} {'delta^2/6':>10} {'entropi(bit)':>12} {'sel>1e-6':>8}")
    for B in (2, 4, 8, 16, 32, 64):
        g, P, H = kuantisasi(B); d = 4 / B
        print(f"{B:>3} {B * B:>5} {2 * math.log2(B):>4.0f} {d:>7.4f} {g:>12.6f} {d * d / 6:>10.6f} {H:>12.4f} {int((P > 1e-6).sum()):>8}")

    print("\n(B) kepala flow, velocity eksak, Euler t: 1 -> 0")
    for s0 in [(0.0, 0.0), (0.5, -0.3), (-1.2, 0.8), (2.0, 2.0)]:
        hasil = {S: flow_euler(s0, S) for S in (1, 2, 5, 20, 100)}
        jarak = float(np.min(np.linalg.norm(MU - hasil[100], axis=1)))
        print(f"dari {s0}: " + "  ".join(f"S={S}: ({v[0]:.6f}, {v[1]:.6f})" for S, v in hasil.items())
              + f"  | jarak ke pusat mode terdekat (S=100) {jarak:.6f}")
    print("DDIM (linear 1.000, trailing), timestep S=5:", ts_trailing(5))
    for s0 in [(0.5, -0.3), (-1.2, 0.8)]:
        print(f"dari {s0}: " + "  ".join(f"S={S}: ({v[0]:.6f}, {v[1]:.6f})" for S, v in ((S, ddim(s0, S)) for S in (1, 5, 50))))

    if a.cepat:
        return
    n = 400
    ref = gmm_sample(n, Rng(12))
    r = Rng(11); Z = np.array([[r.normal(), r.normal()] for _ in range(n)])
    print(f"\nenergy distance terhadap {n} sampel data (Rng(12)); derau awal Rng(11)")
    print("flow  : " + "  ".join(f"S={S}: {energy(np.array([flow_euler(z, S) for z in Z]), ref):.5f}" for S in (1, 2, 5, 10, 20, 50)))
    line = []
    for B in (4, 8, 16, 32):
        _, P, _ = kuantisasi(B); _, _, pusat = tepi(B); rr = Rng(11); Xq = np.zeros((n, 2))
        for i in range(n):
            j = pick(P, rr.uniform()); iy, ix = divmod(j, B); Xq[i] = (pusat[ix], pusat[iy])
        line.append(f"B={B}: {energy(Xq, ref):.5f}")
    print("diskret: " + "  ".join(line))
    print(f"data vs data (Rng(13) vs Rng(12)): {energy(gmm_sample(n, Rng(13)), ref):.5f}")


if __name__ == "__main__":
    main()
