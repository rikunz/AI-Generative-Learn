r"""Akibat mengubah rank r tanpa mengubah α: skala α/r vs α/√r pada langkah Adam pertama.

Modul M23 · rancangan: research/R23-peft-lora.md §2.4 (sidecar skala_alpha). Tingkat verifikasi: [dijalankan] (numpy, < 1 detik).

Satu lapis LoRA, satu contoh x (d = 256), gradien keluaran g. B mulai dari 0, jadi ∂L/∂B = s·g·(Ax)ᵀ dan
langkah Adam pertama per elemen ≈ −η·sign(∂L/∂B) (|m̂/√v̂| = 1 pada langkah pertama). Perubahan keluaran
Δh = s·ΔB·(Ax). Tanda ΔB_ik searah dengan (Ax)_k, sehingga jumlahnya bertambah linear terhadap r:
‖Δh‖ ∝ s·r. Dengan s = α/r hasilnya hampir tidak bergantung r; dengan s = α/√r tumbuh ±√r.
"""
import math

import numpy as np

ALPHA, D, LR = 16, 256, 1e-3


def langkah_pertama(r: int, skema: str, seed: int) -> float:
    g = np.random.default_rng(seed)
    x = g.standard_normal(D); dl = g.standard_normal(D)          # masukan dan ∂L/∂h
    A = g.uniform(-1 / 16, 1 / 16, (r, D))                        # U(±1/√d), seperti kaiming-uniform(a=√5)
    s = ALPHA / r if skema == "alpha/r" else ALPHA / math.sqrt(r)
    dB = -LR * np.sign(s * np.outer(dl, A @ x))                   # langkah Adam pertama ≈ −η·sign(gradien)
    return float(np.linalg.norm(s * dB @ (A @ x)))


print("r     α/r     α/√r    ‖Δh‖ α/r   ‖Δh‖ α/√r   (rata-rata 50 seed)")
for r in (1, 4, 16, 64, 256):
    a = np.mean([langkah_pertama(r, "alpha/r", sd) for sd in range(50)])
    b = np.mean([langkah_pertama(r, "alpha/sqrt(r)", sd) for sd in range(50)])
    print(f"{r:<5d} {ALPHA / r:<7.4g} {ALPHA / math.sqrt(r):<7.4g} {a:10.4f} {b:11.4f}")
