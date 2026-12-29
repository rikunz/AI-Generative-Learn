import numpy as np

for d in (3, 768):
    rng = np.random.default_rng(20261224 + d)           # seed tabel riset
    X = rng.standard_normal((2000, d))                  # 2.000 vektor Gaussian
    n = np.sqrt((X * X).sum(1))                         # norma tiap vektor
    U = X / n[:, None]                                  # arah (panjang 1)
    cs = (U @ U.T)[np.triu_indices(2000, 1)]            # 1.999.000 pasangan i < j
    print(f"d={d:4d}  sd cos {cs.std():.6f}  1/sqrt(d) {1 / np.sqrt(d):.6f}  "
          f"|cos|<0.1 {np.mean(np.abs(cs) < 0.1):.4f}  maks |cos| {np.abs(cs).max():.4f}  "
          f"norma {n.mean():.2f} +- {n.std():.3f}")
