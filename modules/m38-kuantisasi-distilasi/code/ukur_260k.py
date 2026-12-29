"""ukur_260k.py — kuantisasi model stories260K dengan llm_mini/quantize.py, lalu ukur KL, perplexity, top-1.

Tingkat verifikasi: [dijalankan] (inferensi CPU saja, torch 2.16.0+cpu, ±10–40 detik tergantung beban).
Modul: M38, bagian s-mengukur-dampak. Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python ukur_260k.py
Teks evaluasi = 3 cerita pertama korpus260k (ids di sidecar R38, sama dengan lab), 594 token yang diprediksi.
Acuan numpy R38 (kolom *_lab): 8 bit per kanal KL 0,00058 / PPL 3,6857; 4 bit per kanal KL 0,22201 / PPL 4,5015;
4 bit per tensor KL 2,29604 / PPL 36,7109. Selisih kecil wajar (forward torch vs numpy).
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
sys.path.insert(0, str(ROOT / "project"))
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from llm_mini.model import GPT  # noqa: E402
from llm_mini.quantize import quantize_model, evaluate, perplexity, sensitivity_scan  # noqa: E402

torch.set_num_threads(4)
ref = GPT.from_llama2c(hf_hub_download("karpathy/tinyllamas", "stories260K/stories260K.bin"))   # 260.032 parameter
sidecar = json.load(open(ROOT / "research/data/R38-kuantisasi-distilasi.json", encoding="utf-8"))
ids = torch.tensor(sidecar["kuantisasi_260k"]["eval_lab"]["ids"])          # (3, 199): teks evaluasi lab
print(f"fp32: ppl {perplexity(ref, ids):.4f}")
for bits, scheme, gran in [(8, "sym", "channel"), (8, "sym", "tensor"), (4, "sym", "channel"), (4, "asym", "channel"),
                           (4, "sym", "tensor"), (3, "sym", "channel"), (2, "ternary", "channel")]:
    m = evaluate(ref, quantize_model(ref, bits, scheme, gran), ids)
    label = "ternary" if scheme == "ternary" else f"{scheme} {bits} bit"
    print(f"{label:10s} {gran:7s}  kl {m['kl']:.5f}  ppl {m['ppl']:8.4f}  top1 {m['top1']:.3f}")
peka = sensitivity_scan(ref, ids, bits=3, granularity="tensor")             # satu tensor pada satu waktu
print("paling peka :", [(d["name"], round(d["kl"], 4)) for d in peka[:3]])
print("paling tahan:", [(d["name"], round(d["kl"], 4)) for d in peka[-3:]])
