r"""Scaling law Chinchilla: alokasi compute-optimal untuk tiga set konstanta, kurva isoFLOP, dan model nyata
(M16 · s-scaling-laws, lab-chinchilla). Angka yang sama dihitung ulang oleh lab di browser (selftest).

Tingkat verifikasi: [dijalankan] — hitungan non-neural, < 1 detik.
Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\scaling_law.py
"""
import math

# L(N, D) = E + A / N^alpha + B / D^beta   (Hoffmann dkk. 2022, persamaan 2; C = 6ND)
KONSTANTA = {
    "Hoffmann dibulatkan": dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28),          # arXiv 2203.15556
    "Hoffmann nilai TeX": dict(E=1.6934, A=406.4, B=410.7, alpha=0.3392, beta=0.2849),     # menurut arXiv 2404.10102
    "Besiroglu dkk. 2024": dict(E=1.8172, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658),  # arXiv 2404.10102
}


def loss(k, N, D):
    return k["E"] + k["A"] / N ** k["alpha"] + k["B"] / D ** k["beta"]


def optimum(k, C):
    """dL/dN = 0 dengan D = C/(6N)  →  N_opt = G·(C/6)^(β/(α+β)),  G = (αA/(βB))^(1/(α+β))."""
    a, b = k["alpha"], k["beta"]
    G = (a * k["A"] / (b * k["B"])) ** (1 / (a + b))
    N = G * (C / 6) ** (b / (a + b))
    D = C / (6 * N)
    return N, D, loss(k, N, D), b / (a + b)


print("== optimum compute-optimal")
for nama, k in KONSTANTA.items():
    for C in (1e21, 5.76e23, 3.8e25):
        N, D, L, a = optimum(k, C)
        print(f"{nama:21s} C={C:.3g}: N*={N:.4g} D*={D:.4g} D/N={D / N:.2f} L*={L:.4f} (a = {a:.4f})")

print("\n== kurva isoFLOP C = 1e21, Hoffmann dibulatkan")
k = KONSTANTA["Hoffmann dibulatkan"]
for N in (1e8, 3e8, 1e9, 3e9, 1e10):
    print(f"  N={N:.0e}: D={1e21 / (6 * N):.3g} L={loss(k, N, 1e21 / (6 * N)):.4f}")

print("\n== model nyata (konstanta dibulatkan; MoE memakai N aktif dan berada di luar cakupan fit dense)")
for nama, N, D in [("GPT-3 175B", 175e9, 300e9), ("Gopher 280B", 280e9, 300e9), ("Chinchilla 70B", 70e9, 1.4e12),
                   ("Llama 2 70B", 70e9, 2e12), ("Llama 3 405B", 405e9, 15.6e12), ("Pythia 12B", 12e9, 299892736000),
                   ("DeepSeek-V3 (37B aktif)", 37e9, 14.8e12)]:
    C = 6 * N * D
    No, Do, Lo, _ = optimum(k, C)
    print(f"  {nama:24s} C=6ND={C:.4g} D/N={D / N:6.1f} L={loss(k, N, D):.4f} | optimum pada C sama: N*={No:.3g} L*={Lo:.4f}")

print("\n== Kaplan dkk. 2020: L(N) = (N_c/N)^0,076 dengan N_c = 8,8e13 (parameter non-embedding)")
print(f"  L(N = 1e9) = {(8.8e13 / 1e9) ** 0.076:.4f} nat")
print(f"\nPF-day = 1e15 × 24 × 3600 = {1e15 * 24 * 3600:.3g} FLOPs; anggaran Gopher = {5.76e23 / 8.64e19:.0f} PF-days")
