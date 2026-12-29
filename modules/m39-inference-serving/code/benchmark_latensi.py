r"""Ukur TTFT dan TPOT model kecil di CPU dengan loop prefill/decode manual (transformers). [dijalankan] — inferensi saja.

Model: HuggingFaceTB/SmolLM2-135M-Instruct (134.515.008 parameter, fp32 = 538.060.032 byte; Apache-2.0), dari cache
.work/cache/hf (mode offline bila sudah terunduh). Prompt berupa ID acak (seed tetap) supaya panjang persis.
TTFT di sini = satu forward atas seluruh prompt + argmax token pertama (tanpa jaringan dan antrean).
TPOT = rata-rata waktu satu langkah decode dengan cache. Setiap konfigurasi: 1 pemanasan + `--repeat` ulangan, median.

    cd modules/m39-inference-serving
    ..\..\.work\venv\Scripts\python.exe code\benchmark_latensi.py --prompt 32 128 512 1024 --batch 1 4 8 16 --repeat 3

Batas atas lebar pita (perkiraan): 76,8 GB/s ÷ 0,538 GB = 142,7 token/dtk untuk B = 1 di laptop kursus.
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):  # Windows: pipa/berkas memakai cp1252, sehingga λ, ×, → gagal dicetak
    sys.stdout.reconfigure(encoding="utf-8")

import argparse
import os
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
if (Path(os.environ["HF_HOME"]) / "hub" / "models--HuggingFaceTB--SmolLM2-135M-Instruct").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

torch.set_num_threads(4)


def ukur(model, prompt_len: int, batch: int, n_new: int, seed: int = 0) -> dict:
    ids = torch.randint(100, 40000, (batch, prompt_len), generator=torch.Generator().manual_seed(seed))
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)                     # prefill: seluruh prompt sekaligus
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        ttft = time.perf_counter() - t0
        cache = getattr(out, "cache", None) or out.past_key_values    # transformers 5.27.1: forward menerima cache=
        langkah = []
        for _ in range(n_new - 1):                                     # decode: satu token per urutan per langkah
            t1 = time.perf_counter()
            out = model(input_ids=nxt, cache=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            cache = getattr(out, "cache", None) or out.past_key_values
            langkah.append(time.perf_counter() - t1)
    return {"ttft": ttft, "tpot": sum(langkah) / len(langkah)}


def main() -> int:
    ap = argparse.ArgumentParser(description="TTFT/TPOT model kecil di CPU (M39)")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--prompt", type=int, nargs="+", default=[32, 128, 512, 1024])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--batch-prompt", type=int, default=64)
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"transformers {transformers.__version__} | torch {torch.__version__} | thread {torch.get_num_threads()}")
    print(f"{a.model}: {n:,} parameter, {n * 4:,} byte fp32 → batas lebar pita laptop 76,8 GB/s ≈ {76.8e9 / (n * 4):.1f} token/dtk")
    ukur(model, 16, 1, 4)                                              # pemanasan (tidak dicatat)
    print(f"\n-- panjang prompt (B = 1, {a.new} token baru, median {a.repeat} ulangan)")
    for L in a.prompt:
        rs = [ukur(model, L, 1, a.new, seed=k) for k in range(a.repeat)]
        ttft, tpot = statistics.median(r["ttft"] for r in rs), statistics.median(r["tpot"] for r in rs)
        print(f"L={L:5d} B=1 : TTFT {ttft * 1000:7.1f} ms ({L / ttft:6.1f} token/dtk prefill)  TPOT {tpot * 1000:6.2f} ms"
              f"  (rentang TPOT {min(r['tpot'] for r in rs) * 1000:.1f}–{max(r['tpot'] for r in rs) * 1000:.1f})")
    print(f"\n-- ukuran batch (prompt {a.batch_prompt} token, {a.new} token baru, median {a.repeat} ulangan)")
    for B in a.batch:
        rs = [ukur(model, a.batch_prompt, B, a.new, seed=k) for k in range(a.repeat)]
        ttft, tpot = statistics.median(r["ttft"] for r in rs), statistics.median(r["tpot"] for r in rs)
        print(f"L={a.batch_prompt:5d} B={B:2d}: TTFT {ttft * 1000:7.1f} ms  TPOT {tpot * 1000:6.2f} ms  agregat {B / tpot:6.1f} token/dtk"
              f"  per pengguna {1 / tpot:5.1f} token/dtk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
