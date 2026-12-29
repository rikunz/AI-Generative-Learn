"""introspeksi_pustaka.py — signature TransformerLens 4.x dan nnsight 0.8.x untuk kartu fungsi M41.

Tingkat verifikasi: [introspeksi] impor dan inspect.signature saja; tidak ada model yang dimuat.
TransformerLens 4.5.0 meminta transformers<5.24, sedangkan venv kursus memakai 5.27.1, jadi skrip ini dijalankan
dengan venv terpisah (FACTS §2). Di mesin kursus (26 Des 2026): venv riset .work/scratch/riset-M41/venv
(transformer-lens 4.5.0, nnsight 0.8.4, transformers 5.23.0, torch 2.16.0):
    "<venv terpisah>/Scripts/python.exe" introspeksi_pustaka.py
Untuk venv sendiri: uv venv tl4 && uv pip install --python tl4 "transformer-lens==4.5.0" "nnsight==0.8.4"
"""
import importlib.metadata as md
import inspect
import sys
import warnings

warnings.simplefilter("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

print("versi:", {p: md.version(p) for p in ("transformer-lens", "nnsight", "transformers", "torch")})

from transformer_lens.model_bridge import TransformerBridge  # noqa: E402

for nama in ("boot_transformers", "enable_compatibility_mode", "run_with_cache", "run_with_hooks"):
    print(f"TransformerBridge.{nama}{inspect.signature(getattr(TransformerBridge, nama))}")
try:                                                          # API lama (tutorial 2022–2025)
    from transformer_lens import HookedTransformer  # noqa: F401
except ImportError as e:
    print("from transformer_lens import HookedTransformer →", type(e).__name__ + ":", e)
from transformer_lens import utilities  # noqa: E402  (dulu transformer_lens.utils)

print("utilities.get_act_name('z', 3) →", utilities.get_act_name("z", 3))

import nnsight  # noqa: E402
from nnsight import TransformersModel  # noqa: E402

print("TransformersModel.__init__", inspect.signature(TransformersModel.__init__))
print("TransformersModel.trace", inspect.signature(TransformersModel.trace))
print("nnsight.save", inspect.signature(nnsight.save))
print("LanguageModel.__init__", inspect.signature(nnsight.LanguageModel.__init__))
print("MRO LanguageModel:", " → ".join(c.__name__ for c in nnsight.LanguageModel.__mro__[:7]))
