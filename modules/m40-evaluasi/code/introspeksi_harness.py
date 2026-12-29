"""[introspeksi] M40 · Signature dan versi fungsi yang dipakai halaman (kartu fungsi data.js).

- lm-eval, scipy, numpy, Python stdlib: `inspect.signature` pada paket terpasang di venv kursus.
- inspect-ai 0.3.298 TIDAK dipasang (dry-run uv akan menurunkan boto3/botocore/fsspec di venv bersama, R40 §4.3):
  signature `eval()` dibaca STATIS dari sdist dengan `ast`, tanpa impor.
- arena-rank 0.1.1 TIDAK dipasang (mem-pin numpy==2.3.3 dan jax==0.8.1, bentrok dengan venv): signature dibaca STATIS
  dari wheel resmi PyPI (sha256 e0f64e3c…dad3ce, sama dengan metadata PyPI) dengan `zipfile` + `ast`, tanpa impor.

Jalankan dari modules/m40-evaluasi/:
    ../../.work/venv/Scripts/python.exe -I code/introspeksi_harness.py [path_inspect_eval.py] [path_arena_rank.whl]
Tanpa argumen, path default menunjuk ke salinan unduhan di .work/scratch (riset-M40 dan build-M40) bila ada.
"""
import ast
import importlib.metadata as md
import inspect
import math
import statistics
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402
import scipy.stats as st  # noqa: E402
from lm_eval import simple_evaluate  # noqa: E402  (impor malas: dir(lm_eval) tidak menampilkannya)
from lm_eval.tasks import TaskManager  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
INSPECT = ROOT / ".work/scratch/riset-M40/inspect_dl/x/inspect_ai-0.3.298/src/inspect_ai/_eval/eval.py"
WHEEL = ROOT / ".work/scratch/build-M40/dl_arena/arena_rank-0.1.1-py3-none-any.whl"
p_inspect = Path(sys.argv[1]) if len(sys.argv) > 1 else INSPECT
p_wheel = Path(sys.argv[2]) if len(sys.argv) > 2 else WHEEL

print("versi:", {p: md.version(p) for p in ("lm-eval", "scipy", "numpy", "torch")}, "| Python", sys.version.split()[0])
print("lm_eval.simple_evaluate", inspect.signature(simple_evaluate))
print("lm_eval.tasks.TaskManager", inspect.signature(TaskManager.__init__))
print("scipy.stats.binomtest", inspect.signature(st.binomtest))
print("scipy.stats.norm.ppf", inspect.signature(st.norm.ppf))
print("statistics.NormalDist", inspect.signature(statistics.NormalDist))
print("statistics.NormalDist.inv_cdf", inspect.signature(statistics.NormalDist.inv_cdf))
print("math.comb", inspect.signature(math.comb))
print("numpy.std", inspect.signature(np.std))
r = st.binomtest(8, 14, 0.5)
print("binomtest(8, 14).pvalue =", round(r.pvalue, 4), "| tipe:", type(r).__name__)


def sig_of(fn: ast.FunctionDef) -> str:
    return f"{fn.name}({ast.unparse(fn.args)})" + (f" -> {ast.unparse(fn.returns)}" if fn.returns else "")


if p_inspect.exists():                                    # inspect_ai: baca statis, jangan impor
    tree = ast.parse(p_inspect.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eval")
    a = fn.args
    names = [x.arg for x in a.args + a.kwonlyargs]
    keep = ["tasks", "model", "model_args", "task_args", "sandbox", "solver", "limit", "epochs",
            "message_limit", "token_limit", "time_limit", "cost_limit", "model_cost_config", "log_dir", "score"]
    print(f"inspect_ai.eval (statis, {len(names)} parameter + **{a.kwarg.arg if a.kwarg else '-'}):",
          [n for n in names if n in keep], "→", ast.unparse(fn.returns))
else:
    print("inspect_ai: sdist tidak ditemukan, dilewati:", p_inspect)

if p_wheel.exists():                                      # arena_rank: baca statis dari wheel, jangan impor
    z = zipfile.ZipFile(p_wheel)
    for mod, cls, meth in [("arena_rank/models/bradley_terry.py", "BradleyTerry", "__init__"),
                           ("arena_rank/models/bradley_terry.py", "BradleyTerry", "compute_ratings_and_cis"),
                           ("arena_rank/utils/data_utils.py", "PairDataset", "from_pandas")]:
        tree = ast.parse(z.read(mod).decode("utf-8"))
        c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        f = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == meth)
        print(f"arena_rank {cls}.{sig_of(f)}")
else:
    print("arena_rank: wheel tidak ditemukan, dilewati:", p_wheel)
