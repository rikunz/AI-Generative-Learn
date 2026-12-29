"""Kebijakan ambang t/(1+t) pada logit nyata Qwen2.5-0.5B, sebelum dan sesudah temperature scaling.  [dijalankan]

Pemakaian (dari folder modul):
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\ambang_qwen.py

Masukan: logit 4 opsi dari sidecar riset (sama dengan aset kalibrasi-data). Memakai project/llm_mini/calibration.py.
Angka keluaran = R30 §5.2 dan readout Lab 30.2/30.3. Tidak ada model yang dijalankan.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.calibration import answer_threshold, penalized_score, risk_coverage, softmax  # noqa: E402

sc = json.loads((ROOT / "research" / "data" / "R30-halusinasi.json").read_text(encoding="utf-8"))
seri = next(s for s in sc["kalibrasi_data"]["seri"] if s["model"].startswith("Qwen"))
L, y = np.array(seri["logits"]), np.array(seri["kunci"])

for T in (1.0, 1.68):
    p = softmax(L, T)
    conf, benar = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    for t in (1, 3):
        jawab = conf > answer_threshold(t)                 # jawab hanya di atas ambang
        print(f"T={T:<4} t={t}: cakupan {jawab.mean():.3f}  skor {penalized_score(benar, jawab, t):+.4f}")
    cak, risk, aurc = risk_coverage(conf, benar)
    print(f"T={T:<4} risiko pada cakupan 10% {risk[29]:.3f}  AURC {aurc:.4f}  akurasi {benar.mean():.4f}")
benar1 = (L.argmax(axis=1) == y).astype(float)
print("selalu menjawab: t=0", round(penalized_score(benar1, np.ones(300), 0), 4), "| t=1", round(penalized_score(benar1, np.ones(300), 1), 4))
