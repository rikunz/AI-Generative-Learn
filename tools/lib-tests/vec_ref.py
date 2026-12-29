"""Vektor acuan Python untuk tools/lib-tests/vec_check.cjs: PCA dan trustworthiness scikit-learn pada data dari Rng kursus.

Data dibangkitkan dengan llm_mini.rng.Rng (normal() Box–Muller) dalam urutan yang sama dengan VEC.rng di JS.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project"))

import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import trustworthiness  # noqa: E402

from llm_mini.rng import Rng  # noqa: E402


def normals(r: Rng, n: int, d: int) -> np.ndarray:
    return np.array([[r.normal() for _ in range(d)] for _ in range(n)], dtype=np.float64)


def pca_dict(X: np.ndarray, k: int) -> dict:
    p = PCA(n_components=k).fit(X)
    return {"mean": p.mean_.tolist(), "components": p.components_.tolist(), "var": p.explained_variance_.tolist(),
            "evr": p.explained_variance_ratio_.tolist(), "S": p.singular_values_.tolist(), "scores5": p.transform(X)[:5].tolist()}


out: dict = {}
r = Rng(11)
X = normals(r, 120, 10)
for i in range(120):
    X[i, i % 4] += 4.0
Y = X[:, :2] + 0.3 * normals(r, 120, 2)
out["pca"] = pca_dict(X, 3)
out["trust"] = {str(k): float(trustworthiness(X, Y, n_neighbors=k)) for k in (5, 10)}

Xw = normals(Rng(12), 12, 40)                      # n < d → jalur Gram di JS
out["pca_wide"] = pca_dict(Xw, 4)

Xb = normals(Rng(13), 500, 420)                    # d > 400 → iterasi subruang di JS
Xb[:, 0] *= 6.0
Xb[:, 1] *= 4.0
Xb[:, 2] *= 3.0
out["pca_big"] = {k: v for k, v in pca_dict(Xb, 3).items() if k in ("var", "evr", "components")}

json.dump(out, sys.stdout)
