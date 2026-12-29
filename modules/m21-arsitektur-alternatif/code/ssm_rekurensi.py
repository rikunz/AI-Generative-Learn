"""ssm_rekurensi.py — rekurensi state-space selektif, scan paralel, dan memori yang belajar saat inferensi (modul M21).

[dijalankan] Python 3.12 + numpy 2.5.5, CPU, < 2 detik. Tidak ada training.

Isi:
  bobot_token(deltas, lam)    kontribusi token j di state akhir: b_j · Π_{s>j} a_s, a_t = exp(−Δ_t·λ), b_t = Δ_t
  waktu_paruh(a)              langkah sampai kontribusi tinggal 1/2: ln 0,5 / ln a
  selective_scan(...)         SSM diagonal gaya Mamba: h_t = exp(Δ_t A) ⊙ h_{t−1} + Δ_t B_t x_t,  y_t = C_t·h_t + D x_t
  scan_paralel(a, b)          prefix scan asosiatif (a1,b1)∘(a2,b2) = (a1·a2, a2·b1 + b2), kedalaman ⌈log2 T⌉
  memori_titans(...)          contoh mainan memori asosiatif Titans: S_t = η S_{t−1} − θ ∇ℓ, M_t = (1−α) M_{t−1} + S_t

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\ssm_rekurensi.py
"""
from __future__ import annotations

import math

import numpy as np


def bobot_token(deltas, lam: float = 1.0) -> list[float]:
    """SSM skalar: h_t = a_t h_{t−1} + b_t x_t. Bobot token j di h_{T−1} = b_j · Π_{s=j+1}^{T−1} a_s.
    Hasil kali dihitung di ruang log (Σ log a_s = −λ Σ Δ_s) supaya tidak underflow untuk T panjang."""
    d = np.asarray(deltas, dtype=np.float64)
    suffix = np.concatenate([np.cumsum(d[::-1])[::-1][1:], [0.0]])   # Σ_{s>j} Δ_s
    return [float(w) for w in d * np.exp(-lam * suffix)]


def waktu_paruh(a: float) -> float:
    """a^n = 1/2  →  n = ln 0,5 / ln a = ln 2 / (Δ·λ) bila a = exp(−Δλ)."""
    return math.log(0.5) / math.log(a)


def selective_scan(x, delta, A, B, C, D):
    """Scan selektif berurutan (acuan). Shape: x, delta (T, E); A (E, N) negatif; B, C (T, N); D (E,).
    Diskretisasi seperti jalur PyTorch Mamba di transformers 5.27.1: Ā = exp(Δ·A) (ZOH), B̄ = Δ·B (Euler)."""
    T, E = x.shape
    h = np.zeros((E, A.shape[1]))
    y = np.zeros((T, E))
    for t in range(T):
        dA = np.exp(delta[t][:, None] * A)                  # (E, N), tiap entri di (0, 1)
        dB = delta[t][:, None] * B[t][None, :]               # (E, N)
        h = dA * h + dB * x[t][:, None]                      # state berukuran tetap (E, N)
        y[t] = h @ C[t] + D * x[t]                           # C_t juga bergantung masukan
    return y, h


def scan_berurutan(a, b):
    h, out = 0.0 * b[0], []
    for at, bt in zip(a, b):
        h = at * h + bt
        out.append(h)
    return np.array(out)


def scan_paralel(a, b):
    """Hillis–Steele: setelah ronde r, tiap posisi menggabungkan 2^r elemen terakhir. ⌈log2 T⌉ ronde.
    Operator (a1, b1) ∘ (a2, b2) = (a1·a2, a2·b1 + b2) asosiatif, jadi urutan penggabungan boleh diubah."""
    A, Bv = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    T, s, rounds = len(A), 1, 0
    while s < T:
        A2, B2 = A.copy(), Bv.copy()
        B2[s:] = A[s:] * Bv[:-s] + Bv[s:]                    # gabungkan dengan elemen s langkah sebelumnya
        A2[s:] = A[s:] * A[:-s]
        A, Bv, s, rounds = A2, B2, s * 2, rounds + 1
    return Bv, rounds


def memori_titans(pairs, theta=0.5, eta=0.0, alpha=0.0):
    """Memori linear M (d×d) dengan loss asosiatif ℓ = ||M k − v||². ∇ℓ = 2 (M k − v) kᵀ.
    surprise S_t = η S_{t−1} − θ ∇ℓ;  M_t = (1 − α) M_{t−1} + S_t  (Behrouz dkk. 2024, Pers. surprise + lupa)."""
    d = len(pairs[0][0])
    M, S, log = np.zeros((d, d)), np.zeros((d, d)), []
    for k, v in pairs:
        k, v = np.asarray(k, float), np.asarray(v, float)
        err = M @ k - v
        grad = 2.0 * np.outer(err, k)
        S = eta * S - theta * grad
        M = (1 - alpha) * M + S
        log.append((float(np.sum(err ** 2)), M.copy()))
    return M, log


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("1) Bobot token di h_5 (λ = 1, b_t = Δ_t):")
    for nama, d in [("seragam 0,1", [0.1] * 6), ("token-0 penting", [2.0] + [0.05] * 5),
                    ("token-4 menimpa", [2.0, 0.05, 0.05, 0.05, 3.0, 0.05]), ("Δ besar semua", [1.0] * 6)]:
        print(f"   {nama:16s} a_t = {[round(math.exp(-x), 4) for x in d][:2]}…  bobot = {[round(w, 4) for w in bobot_token(d)]}")

    print("\n2) Waktu paruh dan retensi (gerbang konstan a):")
    for a in (0.9, 0.99, 0.999):
        print(f"   a = {a}: paruh = {waktu_paruh(a):.2f} langkah, sisa sesudah 50 langkah = {a ** 50:.5f}, "
              f"sesudah 1.000 langkah = {a ** 1000:.5f}")

    print("\n3) ZOH vs Euler untuk B̄ (skalar A = −λ, λ = 1): ZOH = (1 − e^{−Δλ})/λ, Euler = Δ")
    for dl in (0.01, 0.1, 1.0):
        zoh = (1 - math.exp(-dl)) / 1.0
        print(f"   Δ = {dl}: ZOH = {zoh:.6f}, Euler = {dl:.6f}, rasio Euler/ZOH = {dl / zoh:.4f}")

    print("\n4) Scan selektif acak (T = 12, E = 4 kanal, N = 3 state) dan scan paralel:")
    rng = np.random.default_rng(0)
    T, E, N = 12, 4, 3
    x = rng.normal(size=(T, E))
    delta = np.log1p(np.exp(rng.normal(size=(T, E)) - 1.0))   # softplus → Δ > 0
    A = -np.exp(rng.normal(size=(E, N)))                      # A = −exp(A_log), negatif
    B, C, D = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.normal(size=E)
    y, h = selective_scan(x, delta, A, B, C, D)
    print(f"   y shape {y.shape}, state akhir shape {h.shape} (tetap, tidak bergantung T)")
    a_seq = np.exp(delta[:, 0] * A[0, 0])                     # satu kanal, satu state: rekurensi skalar
    b_seq = delta[:, 0] * B[:, 0] * x[:, 0]
    hp, r = scan_paralel(a_seq, b_seq)
    hs = scan_berurutan(a_seq, b_seq)
    print(f"   scan paralel {r} ronde untuk T = {T}; galat maks vs berurutan = {np.max(np.abs(hp - hs)):.2e}")
    a_long = np.exp(-rng.uniform(0.0, 0.2, size=4096))
    b_long = rng.normal(size=4096)
    hp, r = scan_paralel(a_long, b_long)
    print(f"   T = 4.096: {r} ronde; galat maks = {np.max(np.abs(hp - scan_berurutan(a_long, b_long))):.2e}")

    print("\n5) Memori inferensi: state SSM tetap vs KV cache tumbuh")
    d, Ex, Nst, kconv = 64, 2, 16, 4
    print(f"   Mamba mini per layer: E·d·N + E·d·k_conv = {Ex * d * Nst} + {Ex * d * kconv} = {Ex * d * (Nst + kconv)} angka")
    kv = 2 * 32 * 8 * 128 * 2                                  # 2 (K,V) · L · n_kv · d_head · byte bf16
    print(f"   KV Llama-3.1-8B: 2·32·8·128·2 = {kv} byte/token → {kv * 131072 / 2 ** 30:.1f} GiB pada 131.072 token")

    print("\n6) Contoh mainan memori Titans (d = 2, θ = 0,5, η = 0, α = 0):")
    pairs = [([1, 0], [0, 1]), ([0, 1], [1, 1]), ([1, 0], [0, 1])]
    M, log = memori_titans(pairs)
    for j, (e, Mj) in enumerate(log):
        print(f"   token {j}: kejutan ||M k − v||² sebelum tulis = {e:.3f}; M = {Mj.tolist()}")
    print(f"   M·[1,0] = {(M @ np.array([1, 0])).tolist()}, M·[0,1] = {(M @ np.array([0, 1])).tolist()}")
    M2, log2 = memori_titans(pairs, alpha=0.5)
    print(f"   dengan gerbang lupa α = 0,5: M·[1,0] = {(M2 @ np.array([1, 0])).tolist()}, "
          f"M·[0,1] = {(M2 @ np.array([0, 1])).tolist()}")


if __name__ == "__main__":
    main()
