r"""Model merging pada task vector mainan: rata-rata, task arithmetic, TIES, DARE, Fisher; jebakan suku silang LoRA.

Modul M23 · rancangan: research/R23-peft-lora.md §2.7, §7.4 (vektor uji tv_merging). Algoritma sama dengan lab-merging.
Tingkat verifikasi: [dijalankan] (numpy, < 1 detik).

Loss tugas t: L_t(θ) = ½ Σ_i h_{t,i} (θ_i − τ_{t,i})², base θ₀ = 0, 12 koordinat. Model spesialis tugas t = τ_t.
Aturan trim TIES yang dipakai (sama dengan sidecar R23): simpan setiap koordinat dengan |τ| ≥ nilai |τ| terbesar ke-k,
k = round(density · 12); nilai SERI di batas ikut disimpan. Tanda terpilih 0 → +.
"""
from __future__ import annotations

import numpy as np

T1 = np.array([0.9, -0.4, 0.05, 0.7, -0.6, 0.02, 0.3, -0.8, 0.1, 0.5, -0.05, 0.4])
T2 = np.array([-0.7, -0.5, 0.6, 0.03, 0.4, -0.9, 0.35, 0.1, -0.02, 0.45, 0.6, -0.3])
H1 = np.array([1.0, 0.5, 0.1, 1.0, 0.8, 0.1, 0.5, 1.0, 0.1, 0.6, 0.1, 0.5])
H2 = np.array([0.8, 0.5, 1.0, 0.1, 0.6, 1.0, 0.5, 0.1, 0.1, 0.6, 0.9, 0.4])
# Mask DARE tetap dari sidecar (numpy seed 7, p = 0,5): True = koordinat dibuang
M1 = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1], bool)
M2 = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1], bool)


def loss(th, t, h):
    return 0.5 * float(np.sum(h * (th - t) ** 2))


def trim(t, d):
    k = int(round(d * t.size))
    thr = np.sort(np.abs(t))[::-1][k - 1]
    return np.where(np.abs(t) >= thr, t, 0.0)                  # seri di batas ikut disimpan


def ties(ts, d, metode="total"):
    T = np.stack([trim(t, d) for t in ts])
    s = np.sign(T.sum(0)) if metode == "total" else np.sign(np.sign(T).sum(0))
    s[s == 0] = 1                                             # tanda 0 → +
    setuju = (np.sign(T) == s) & (T != 0)
    n = setuju.sum(0)
    return np.where(n > 0, (T * setuju).sum(0) / np.maximum(n, 1), 0.0), T, s


def dare(t, mask, p):
    return t * (~mask) / (1 - p)                              # buang, lalu skala 1/(1−p)


def main():
    np.set_printoptions(precision=4, suppress=True)
    hasil = {
        "base θ₀ = 0": np.zeros(12),
        "rata-rata (τ1+τ2)/2": (T1 + T2) / 2,
        "task arithmetic λ=1": T1 + T2,
        "task arithmetic λ=0,6": 0.6 * (T1 + T2),
        "TIES density 1,0": ties([T1, T2], 1.0)[0],
        "TIES density 0,5": ties([T1, T2], 0.5)[0],
        "DARE p=0,5 + rata-rata": (dare(T1, M1, 0.5) + dare(T2, M2, 0.5)) / 2,
        "Fisher (oracle)": (H1 * T1 + H2 * T2) / (H1 + H2),
    }
    print("Preset 1 (konflik nyata) — loss tugas 1 / tugas 2 / jumlah")
    for k, th in hasil.items():
        l1, l2 = loss(th, T1, H1), loss(th, T2, H2)
        print(f"  {k:24s} {l1:.4f}  {l2:.4f}  {l1 + l2:.4f}")
    print(f"  spesialis: L1(τ1) = {loss(T1, T1, H1):.4f}, L2(τ1) = {loss(T1, T2, H2):.4f}; L2(τ2) = 0, L1(τ2) = {loss(T2, T1, H1):.4f}")
    konflik = int(np.sum(np.sign(T1) * np.sign(T2) < 0))
    th, T, s = ties([T1, T2], 0.5)
    print(f"  koordinat berkonflik tanda: {konflik} dari 12 · trim1 berisi {int(np.count_nonzero(T[0]))} nilai (seri |0,4|)")
    print("  tanda terpilih TIES d=0,5:", "".join("+" if v > 0 else "−" for v in s))
    print("  θ TIES d=0,5:", th)

    # Preset 4: premis TIES (nilai besar tiap tugas hampir terpisah; konflik hanya pada nilai kecil)
    t1 = np.array([1.0, 0, 0.8, 0, 0.03, -0.04, 0.02, -0.03, 0.05, -0.02, 0, 0.6])
    t2 = np.array([-0.03, 0.9, 0.04, -0.7, 0, 0.02, -0.05, 0.03, -0.02, 0.04, 0.8, 0.02])
    h1 = np.array([6.02997, 0.05, 3.87718, 0.05, 0.05538, 0.05957, 0.05239, 0.05538, 0.06495, 0.05239, 0.05, 2.20279])
    h2 = np.array([0.05554, 5.03794, 0.05985, 3.0674, 0.05, 0.05246, 0.06539, 0.05554, 0.05246, 0.05985, 3.99109, 0.05246])
    print("Preset 4 (premis TIES) — loss tugas 1 / tugas 2")
    for k, th in {"rata-rata": (t1 + t2) / 2, "task arithmetic λ=1": t1 + t2, "TIES density 0,3": ties([t1, t2], 0.3)[0],
                  "TIES density 1,0": ties([t1, t2], 1.0)[0], "Fisher (oracle)": (h1 * t1 + h2 * t2) / (h1 + h2)}.items():
        print(f"  {k:24s} {loss(th, t1, h1):.5f}  {loss(th, t2, h2):.5f}")

    # Jebakan menggabungkan adapter LoRA: menjumlah A dan B terpisah ≠ menjumlah ΔW
    b1, a1 = np.array([[1.0], [0.0]]), np.array([[1.0, 0.0]])
    b2, a2 = np.array([[0.0], [1.0]]), np.array([[0.0, 1.0]])
    w = 0.5
    eksak = w * b1 @ a1 + w * b2 @ a2                           # = combination_type 'cat' (eksak)
    B = np.sqrt(w) * b1 + np.sqrt(w) * b2                      # gaya 'linear' peft: bobot √w ke A dan ke B
    A = np.sqrt(w) * a1 + np.sqrt(w) * a2
    print("LoRA 2×2: ΔW eksak (cat) =", eksak.tolist(), "| 'linear' (A, B dijumlah terpisah) =", np.round(B @ A, 4).tolist())


if __name__ == "__main__":
    main()
