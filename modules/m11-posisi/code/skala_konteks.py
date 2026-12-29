"""M11 · Mengapa RoPE gagal di luar panjang training, dan bagaimana PI, NTK-aware, YaRN, llama3 mengubah frekuensi.

Tingkat verifikasi: [dijalankan] — numpy + llm_mini.rope, < 2 detik. Tidak ada model yang dimuat.
Rumus: Chen dkk. 2023 (PI), Peng dkk. 2023 §3 (NTK-aware, NTK-by-parts, YaRN), kode transformers 5.27.1 (llama3,
longrope, proportional). Notasi: θ_i = base^(−2i/D), λ_i = 2π/θ_i, L = panjang training.
Jalankan dari folder modules/m11-posisi/:  python code/skala_konteks.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rope import rope_inv_freq  # noqa: E402


def thetas(D: int, base: float) -> np.ndarray:
    return base ** (-np.arange(0, D, 2) / D)


def ntk_base(base: float, s: float, D: int) -> float:
    """NTK-aware: b' = b·s^(D/(D−2)) → pasangan 0 tetap, pasangan terakhir dibagi tepat s."""
    return base * s ** (D / (D - 2))


def sudut_baru(theta: np.ndarray, theta_eff: np.ndarray, L: int, k: float) -> int:
    """Pasangan yang di panjang k·L mencapai sudut di luar busur training [0, L·θ_i] padahal busur itu < 2π."""
    seen, new = L * theta, k * L * theta_eff
    return int(((new > seen * (1 + 1e-12)) & (seen < 2 * math.pi)).sum())


def gamma_paper(r: np.ndarray, a: float = 1, b: float = 32) -> np.ndarray:
    return np.clip((r - a) / (b - a), 0, 1)


def gamma_kode(D: int, base: float, L: int, a: float = 1, b: float = 32, truncate: bool = False) -> np.ndarray:
    cd = lambda n: D * math.log(L / (n * 2 * math.pi)) / (2 * math.log(base))  # noqa: E731
    lo, hi = cd(b), cd(a)
    if truncate:
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, D - 1)
    return 1 - np.clip((np.arange(D // 2) - lo) / (hi - lo), 0, 1), lo, hi


def main() -> None:
    D, base, L = 128, 1e4, 4096
    th = thetas(D, base)
    lam = 2 * math.pi / th
    lambat = np.nonzero(lam > L)[0]
    print(f"D={D}, base=1e4, L={L}: {len(lambat)} pasangan dengan λ > L, mulai i = {lambat[0]}; λ_63 = {lam[-1]:.2f}")
    for k in (2, 4, 8):
        s = k
        bn = ntk_base(base, s, D)
        print(f"  ×{k}: sudut baru tanpa skala {sudut_baru(th, th, L, k)} | PI {sudut_baru(th, th / s, L, k)} | "
              f"NTK {sudut_baru(th, thetas(D, bn), L, k)}")
    for s in (4, 8):
        bn = ntk_base(base, s, D)
        idx = [0, 1, 16, 32, 48, 63]
        print(f"NTK s={s}: b' = {bn:.4f}; θ'/θ di i = {idx}:", np.round(thetas(D, bn)[idx] / th[idx], 4).tolist())

    # YaRN konfigurasi gpt-oss (D 64, base 150.000, s 32, L 4096, truncate False)
    Dg, bg, sg = 64, 150000.0, 32
    gk, lo, hi = gamma_kode(Dg, bg, L)
    r = L / (2 * math.pi / thetas(Dg, bg))
    print(f"YaRN gpt-oss: batas indeks {lo:.4f} dan {hi:.4f}; suhu sqrt(1/t) = 0,1·ln 32 + 1 = {0.1 * math.log(32) + 1:.7f}")
    print("  pasangan | r = L/λ | γ paper | γ kode")
    for i in (8, 9, 12, 15, 17, 18):
        print(f"  {i:8d} | {r[i]:7.3f} | {gamma_paper(r)[i]:7.4f} | {gk[i]:6.4f}")
    inv = rope_inv_freq(Dg, bg, scaling={"rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": L,
                                         "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False}).numpy()
    print("  θ' 4 terakhir:", [f"{v:.4e}" for v in inv[-4:]])

    # llama3, LongRoPE, proportional
    print(f"LongRoPE Phi-4-mini (s = 131072/4096 = 32): faktor attention sqrt(1 + ln 32/ln 4096) = "
          f"{math.sqrt(1 + math.log(32) / math.log(4096)):.6f}")
    hd, rp = 512, int(0.25 * 512 // 2)                          # Gemma 4 global: proportional 0,25
    th_g = 1e6 ** (-np.arange(0, 2 * rp, 2) / hd)
    print(f"Gemma 4 global (head 512, θ 1e6, proportional 0,25): {rp} dari {hd // 2} pasangan diputar; "
          f"λ terpanjang {2 * math.pi / th_g[-1]:.2f} token")
    th_q = 1e7 ** (-np.arange(0, 64, 2) / 64)                   # Qwen3.5: head 256 × 0,25 = 64 dimensi diputar
    print(f"Qwen3.5 (head 256, partial 0,25, θ 1e7): 32 pasangan; λ terpanjang {2 * math.pi / th_q[-1]:.4g} token")
    print("λ terpanjang head 128 per θ:", " | ".join(
        f"{b:g}: {2 * math.pi / thetas(128, b)[-1]:.4g}" for b in (1e4, 5e5, 1e6, 1e7, 1e9)))


if __name__ == "__main__":
    main()
