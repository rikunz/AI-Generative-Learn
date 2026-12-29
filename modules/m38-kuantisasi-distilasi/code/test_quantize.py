"""test_quantize.py — uji smoke project/llm_mini/quantize.py (pemilik M38). Untuk disalin orchestrator ke project/tests/.

Tingkat verifikasi: [smoke] (< 60 detik CPU; inferensi model 260K saja, tanpa training).
Jalankan dari root kursus:
    .work/venv/Scripts/python.exe -m pytest -q modules/m38-kuantisasi-distilasi/code/test_quantize.py
Memeriksa: angka contoh R38 §2.2 persis, galat <= s/2, pembulatan ke genap, per tensor vs per kanal, ternary
absmean, dekuantisasi, STE, dan pada stories260K: KL/PPL dekat acuan numpy R38, model asli tidak berubah,
weight tying tetap, embedding teratas pada pemindaian kepekaan 3 bit per tensor.
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.quantize import (dequantize, evaluate, fake_quant_ste, kl_to_reference, logical_tensors,  # noqa: E402
                               perplexity, quantize_model, quantize_tensor, sensitivity_scan)

torch.set_num_threads(4)
X6 = torch.tensor([[-1.30, -0.45, 0.07, 0.38, 0.91, 2.40]], dtype=torch.float64)


@pytest.mark.parametrize("bits,scheme,q_exp,z_exp", [
    (8, "asym", [0, 59, 95, 116, 153, 255], 90), (4, "asym", [0, 3, 5, 7, 9, 15], 5), (3, "asym", [0, 1, 2, 3, 4, 7], 2),
    (8, "sym", [-69, -24, 4, 20, 48, 127], 0), (4, "sym", [-4, -1, 0, 1, 3, 7], 0), (3, "sym", [-2, -1, 0, 0, 1, 3], 0)])
def test_vektor_6_angka(bits, scheme, q_exp, z_exp):
    w_hat, info = quantize_tensor(X6, bits, scheme, "tensor")
    assert info["q"].tolist() == [q_exp]
    z = 0 if info["zero_point"] is None else int(info["zero_point"])
    assert z == z_exp


def test_nilai_dekuantisasi_asym4():
    w_hat, info = quantize_tensor(X6, 4, "asym", "tensor")
    assert torch.allclose(w_hat, torch.tensor([[-1.233333, -0.493333, 0.0, 0.493333, 0.986667, 2.466667]], dtype=torch.float64), atol=1e-6)
    assert torch.allclose(dequantize(info["q"], info["scale"], info["zero_point"]), w_hat)


@pytest.mark.parametrize("scheme", ["sym", "asym"])
@pytest.mark.parametrize("gran", ["tensor", "channel", "block"])
def test_galat_maks_setengah_skala(scheme, gran):
    g = torch.Generator().manual_seed(38)
    w = torch.randn(16, 96, generator=g, dtype=torch.float64) * 0.1
    for bits in (8, 4, 3):
        w_hat, info = quantize_tensor(w, bits, scheme, gran, block=32)
        s = info["scale"]
        if gran == "block":
            s = s.expand(-1, -1, 32).reshape(16, -1)[:, :96]
        assert ((w - w_hat).abs() <= s / 2 + 1e-12).all()


def test_pembulatan_ke_genap():
    w = torch.tensor([[2.5, -2.5, 3.5, -3.5, 7.0]], dtype=torch.float64)       # s = 7/7 = 1 → tepat di .5
    _, info = quantize_tensor(w, 4, "sym", "tensor")
    assert info["q"].tolist() == [[2, -2, 4, -4, 7]]                            # Math.round JS: [3, -2, 4, -3, 7]


def test_per_tensor_vs_per_kanal():
    W = torch.tensor([[0.02, -0.05, 0.03, 0.01], [1.2, -0.4, 0.8, -2.0]], dtype=torch.float64)
    t, it = quantize_tensor(W, 4, "sym", "tensor")
    c, ic = quantize_tensor(W, 4, "sym", "channel")
    assert it["q"][0].tolist() == [0, 0, 0, 0] and ic["q"][0].tolist() == [3, -7, 4, 1]
    rel = lambda a, b: float((a - b).norm() / b.norm())                       # noqa: E731
    assert rel(t[0], W[0]) == pytest.approx(1.0) and rel(c[0], W[0]) == pytest.approx(0.056033, abs=1e-5)


def test_ternary_absmean():
    w = torch.tensor([[0.31, -0.02, -0.47, 0.08, 0.15, -0.26]], dtype=torch.float64)
    w_hat, info = quantize_tensor(w, 2, "ternary", "tensor")
    assert float(info["scale"]) == pytest.approx(0.215)
    assert info["q"].tolist() == [[1, 0, -1, 0, 1, -1]]


def test_ste_gradien_identitas():
    w = torch.tensor([[0.31, -0.02, -0.47, 0.08], [1.20, -0.40, 0.80, -2.00]], requires_grad=True)
    (fake_quant_ste(w) @ torch.tensor([1.0, 2.0, 3.0, 4.0])).sum().backward()
    assert w.grad.tolist() == [[1.0, 2.0, 3.0, 4.0]] * 2


# ---------------------------------------------------------------- model 260K (dilewati bila bobot tidak tersedia)
@pytest.fixture(scope="module")
def ref_ids():
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("karpathy/tinyllamas", "stories260K/stories260K.bin", local_files_only=True)
    except Exception:
        pytest.skip("stories260K.bin tidak ada di cache HF")
    from llm_mini.model import GPT
    sidecar = json.load(open(ROOT / "research" / "data" / "R38-kuantisasi-distilasi.json", encoding="utf-8"))
    return GPT.from_llama2c(path), torch.tensor(sidecar["kuantisasi_260k"]["eval_lab"]["ids"])


def test_260k_angka_acuan(ref_ids):
    ref, ids = ref_ids
    assert perplexity(ref, ids) == pytest.approx(3.693972, abs=1e-3)
    m8 = evaluate(ref, quantize_model(ref, 8, "sym", "channel"), ids)
    assert m8["kl"] == pytest.approx(0.000579, rel=0.05) and m8["ppl"] == pytest.approx(3.6857, abs=0.01)
    m4 = evaluate(ref, quantize_model(ref, 4, "sym", "tensor"), ids)
    assert m4["kl"] == pytest.approx(2.29604, rel=0.02) and m4["ppl"] == pytest.approx(36.71, rel=0.02)


def test_260k_model_asli_utuh_dan_tying(ref_ids):
    ref, ids = ref_ids
    w0 = ref.transformer.wte.weight.detach().clone()
    q = quantize_model(ref, 4, "sym", "channel")
    assert torch.equal(ref.transformer.wte.weight, w0)                          # ref tidak berubah
    assert q.transformer.wte.weight.data_ptr() == q.lm_head.weight.data_ptr()   # weight tying tetap
    assert len(logical_tensors(ref)) == 36
    assert kl_to_reference(ref, quantize_model(ref, 4, "sym", "channel", include_embedding=False), ids) < kl_to_reference(ref, q, ids)


def test_260k_kepekaan_embedding_teratas(ref_ids):
    ref, ids = ref_ids
    hasil = sensitivity_scan(ref, ids, bits=3, granularity="tensor")
    assert hasil[0]["name"] == "emb" and hasil[0]["kl"] == pytest.approx(1.696594, rel=0.02)
    assert hasil[0]["kl"] / hasil[-1]["kl"] > 40                                 # kepekaan tidak merata
