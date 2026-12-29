"""Uji project/llm_mini/calibration.py terhadap vektor R30 (§2.3, §2.4, §4.1, §5.2, §7.2).  [dijalankan, pytest < 5 detik]

Pemakaian (dari root proyek):
    .work\\venv\\Scripts\\python.exe -m pytest -q modules\\m30-halusinasi\\code\\test_calibration.py

Disalin orchestrator ke project/tests/ bila diperlukan (berkas uji tidak tercantum di OWNERSHIP).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import calibration as cal  # noqa: E402

CONF20 = [0.95, 0.92, 0.91, 0.88, 0.85, 0.83, 0.78, 0.75, 0.72, 0.70, 0.66, 0.62, 0.58, 0.55, 0.51, 0.45, 0.42, 0.38, 0.33, 0.30]
BENAR20 = [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0]


def test_ece_contoh_20():
    assert round(cal.ece(CONF20, BENAR20), 4) == 0.2195
    bins = cal.reliability_bins(CONF20, BENAR20)
    assert [b["n"] for b in bins] == [0, 0, 1, 2, 2, 3, 3, 3, 3, 3]
    assert round(bins[7]["acc"], 4) == 0.3333 and round(bins[7]["conf"], 4) == 0.75


def test_tepi_bin():
    idx = [next(i for i, b in enumerate(cal.reliability_bins([c], [1])) if b["n"]) for c in (0.0, 0.1000001, 0.3, 0.7, 1.0)]
    assert idx == [0, 1, 2, 6, 9]


def test_risiko_cakupan():
    cak, risk, aurc = cal.risk_coverage(CONF20, BENAR20)
    assert round(aurc, 4) == 0.3906
    assert round(float(risk[9]), 4) == 0.4 and cak[9] == 0.5
    assert round(float(risk[2]), 4) == 0.3333 and float(risk[1]) == 0.0


def test_ambang_dan_skor():
    assert [round(cal.answer_threshold(t), 4) for t in (0, 1, 3, 9)] == [0.0, 0.5, 0.75, 0.9]
    c = np.array(CONF20)
    assert round(cal.penalized_score(BENAR20, c > 0.5, 1), 4) == 0.05
    assert round(cal.penalized_score(BENAR20, np.ones(20), 1), 4) == -0.1
    with pytest.raises(ValueError):
        cal.answer_threshold(-1)


def test_softmax_dan_temperature():
    L = np.array([[2.0, 0.5, 0.1, -1.0], [0.2, 0.1, 0.0, 0.3], [3.0, -1.0, -1.0, -1.0]])
    assert np.allclose(np.round(cal.softmax(L)[0], 4), [0.703, 0.1569, 0.1051, 0.035])
    assert np.allclose(np.round(cal.softmax(L, 2.0)[0], 4), [0.4803, 0.2269, 0.1857, 0.1072])
    for T in (0.25, 1.68, 10.0):            # argmax tidak berubah untuk T > 0 berapa pun
        assert (cal.softmax(L, T).argmax(1) == L.argmax(1)).all()
    p = cal.softmax(L)
    assert abs(cal.nll(p, [0, 3, 0]) - float(-np.log(p[[0, 1, 2], [0, 3, 0]]).mean())) < 1e-12
    assert abs(cal.brier([[1.0, 0.0], [0.5, 0.5]], [0, 1]) - 0.25) < 1e-12


def test_temperature_sintetis():
    """Data sintetis R30 §2.3 (hitung.py, RandomState(0)): T* = 1,80, ECE 0,115 → 0,0545, akurasi tetap 0,6325."""
    rng = np.random.RandomState(0)
    n, K = 400, 4
    q = rng.uniform(0.3, 0.95, size=n)
    benar = (rng.uniform(size=n) < q).astype(int)
    L = np.zeros((n, K)); L[:, 0] = 2.5 * np.log(q / (1 - q)) + 1.5
    lab = np.where(benar == 1, 0, rng.randint(1, K, size=n))
    t = cal.fit_temperature(L, lab)
    assert t == pytest.approx(1.80)
    s1, st = cal.summarize(L, lab, 1.0), cal.summarize(L, lab, t)
    assert round(s1["ece"], 3) == 0.115 and round(st["ece"], 4) == 0.0545
    assert s1["akurasi"] == st["akurasi"] == pytest.approx(0.6325)


def test_seri_qwen_sidecar():
    """Logit nyata Qwen2.5-0.5B (bf16) di sidecar R30: ECE 0,0926 → 0,0419 dengan T* 1,68; akurasi tetap 0,46."""
    sc = json.loads((ROOT / "research" / "data" / "R30-halusinasi.json").read_text(encoding="utf-8"))
    s = next(x for x in sc["kalibrasi_data"]["seri"] if x["model"].startswith("Qwen"))
    L, y = np.array(s["logits"]), np.array(s["kunci"])
    t = cal.fit_temperature(L, y)
    a, b = cal.summarize(L, y), cal.summarize(L, y, t)
    assert t == pytest.approx(1.68)
    assert round(a["ece"], 4) == 0.0926 and round(b["ece"], 4) == 0.0419
    assert a["akurasi"] == b["akurasi"] == pytest.approx(0.46)
    assert a["sebaran_prediksi"] == [92, 81, 63, 64]
    genap = np.arange(len(y)) % 2 == 0
    assert cal.fit_temperature(L[genap], y[genap]) == pytest.approx(1.64)
