"""[dijalankan] M40 · Harness publik pada tugas mungil di CPU: lm-eval 0.4.13 `simple_evaluate`.

Model: HuggingFaceTB/SmolLM2-135M (base, Apache-2.0, ±270 MB float32) dari cache HF kursus, mode offline.
Tugas: 20 soal pilihan ganda berbahasa Indonesia tulisan sendiri (code/harness/soal_mini.jsonl), dua template:
  A = "Pertanyaan: {{question}}\\nJawaban:"   B = "{{question}}"   (lihat mini_id_mc_a.yaml / mini_id_mc_b.yaml)
Yang ditunjukkan: (1) skor bergantung template prompt; (2) 20 soal terlalu sedikit untuk membedakan apa pun;
(3) `acc_stderr` lm-eval = √(p(1−p)/(n−1)), bukan CI; (4) `log_samples=True` memberi skor per soal untuk uji berpasangan.

Jalankan dari modules/m40-evaluasi/:
    ../../.work/venv/Scripts/python.exe -I code/harness_contoh.py
Waktu: ±20–60 detik di CPU (ditambah antre slot torch bila proses lain berjalan). Peringatan "fatal: not a git
repository" dari lm-eval tidak berbahaya.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent / "harness"
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")                       # model sudah ada di cache kursus
sys.path.insert(0, str(ROOT / "project"))

import torch  # noqa: E402

torch.set_num_threads(4)
from lm_eval import simple_evaluate  # noqa: E402
from lm_eval.tasks import TaskManager  # noqa: E402

from llm_mini import eval as ev  # noqa: E402  (uji berpasangan dan Wilson dari proyek, pemilik M40)

os.chdir(HERE)                                                       # data_files di YAML relatif ke folder ini
tm = TaskManager(include_path=str(HERE))
t0 = time.time()
res = simple_evaluate(
    model="hf",
    model_args={"pretrained": "HuggingFaceTB/SmolLM2-135M", "dtype": "float32"},
    tasks=["mini_id_mc_a", "mini_id_mc_b"],
    task_manager=tm,
    device="cpu",
    batch_size=8,
    num_fewshot=0,
    bootstrap_iters=1000,      # hanya untuk metrik non-mean; acc/acc_norm memakai rumus SE
    log_samples=True,          # simpan keluaran per soal (kunci "samples")
    random_seed=0,
)
print(f"detik simple_evaluate: {time.time() - t0:.1f}")
print("tipe hasil:", type(res).__name__, "| kunci:", sorted(res.keys()))
per = {}
for task, m in res["results"].items():
    print(task, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
for task, samples in res["samples"].items():
    per[task] = [int(s["acc"]) for s in sorted(samples, key=lambda s: s["doc_id"])]
print("kunci satu sampel:", sorted(res["samples"]["mini_id_mc_a"][0].keys()))
a, b = per["mini_id_mc_a"], per["mini_id_mc_b"]
print("per_item A:", a)
print("per_item B:", b)
pd = ev.paired_diff(a, b)
lo, hi = ev.wilson(sum(a), len(a))
print(f"A {sum(a)}/{len(a)} Wilson95 [{lo:.3f}; {hi:.3f}] | stderr gaya lm-eval {ev.stderr_lm_eval(a):.4f}")
print(f"A − B = {pd['diff']:+.2f} (A-saja {pd['b']}, B-saja {pd['c']}), SE berpasangan {pd['se']:.4f}, "
      f"CI95 [{pd['ci'][0]:+.3f}; {pd['ci'][1]:+.3f}], McNemar eksak p = {pd['p_mcnemar']:.3f}")
print("hash prompt soal 0:", res["samples"]["mini_id_mc_a"][0].get("prompt_hash", "-")[:16], "vs",
      res["samples"]["mini_id_mc_b"][0].get("prompt_hash", "-")[:16])
json.dump(per, open(ROOT / ".work" / "scratch" / "build-M40" / "harness_per_item.json", "w"))
