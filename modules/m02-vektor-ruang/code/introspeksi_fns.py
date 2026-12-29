"""M02 · introspeksi_fns.py — signature semua fungsi di kartu fungsi modul, dari versi yang terpasang.

Tingkat verifikasi: [introspeksi]. Banyak fungsi torch adalah builtin C sehingga inspect.signature gagal;
untuk fungsi itu baris pertama docstring dipakai sebagai sumber signature.
"""
import inspect
import sys

import einops
import numpy as np
import sklearn
import sklearn.random_projection
import torch
import torch.nn.functional as F

FUNGSI = {
    "torch.tensor": torch.tensor, "torch.dot": torch.dot, "torch.matmul": torch.matmul,
    "torch.einsum": torch.einsum, "torch.linalg.norm": torch.linalg.norm,
    "torch.nn.functional.cosine_similarity": F.cosine_similarity, "torch.nn.functional.normalize": F.normalize,
    "torch.linalg.svd": torch.linalg.svd, "torch.Tensor.reshape": torch.Tensor.reshape,
    "torch.Tensor.permute": torch.Tensor.permute, "torch.broadcast_shapes": torch.broadcast_shapes,
    "einops.rearrange": einops.rearrange,
    # fungsi lain yang muncul di kode modul
    "torch.arange": torch.arange, "torch.Tensor.view": torch.Tensor.view, "torch.Tensor.transpose": torch.Tensor.transpose,
    "torch.Tensor.mean": torch.Tensor.mean, "torch.allclose": torch.allclose, "torch.equal": torch.equal,
    "torch.diag": torch.diag, "torch.linalg.svdvals": torch.linalg.svdvals,
    "numpy.random.default_rng": np.random.default_rng, "numpy.triu_indices": np.triu_indices,
    "sklearn.random_projection.johnson_lindenstrauss_min_dim": sklearn.random_projection.johnson_lindenstrauss_min_dim,
}


def signature(f):
    try:
        return "inspect  ", str(inspect.signature(f))
    except (TypeError, ValueError):
        doc = (f.__doc__ or "").strip().splitlines()
        return "docstring", doc[0] if doc else "?"


print("python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", np.__version__,
      "| einops", einops.__version__, "| scikit-learn", sklearn.__version__)
for nama, f in FUNGSI.items():
    sumber, sig = signature(f)
    print(f"{nama:56s} [{sumber}] {sig}")
