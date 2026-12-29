"""Uji project/llm_mini/eval.py (pemilik M40) terhadap vektor R40 §2.6, §4.7, §7.1 + smoke GPT mini acak.

Jalankan dari root proyek:
    .work/venv/Scripts/python.exe -m pytest -q -p no:cacheprovider modules/m40-evaluasi/code/test_eval.py
Tingkat: [dijalankan] untuk statistik dan Bahasa Mini; [smoke] untuk GPT mini berbobot ACAK (tidak dilatih,
hanya membuktikan adaptor GPT berjalan: PPL ≈ ukuran vocab, akurasi di sekitar tebakan acak). Total < 60 detik.
Orchestrator boleh menyalin berkas ini ke project/tests/test_eval.py (pola M27/M28).
"""
import dataclasses
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini import bahasa_mini as bm  # noqa: E402
from llm_mini import eval as ev  # noqa: E402


def test_interval_satu_skor():
    lo, hi = ev.wilson(24, 78)
    assert (round(lo, 4), round(hi, 4)) == (0.2163, 0.4171)
    lo, hi = ev.wilson(5, 20)
    assert (round(lo, 3), round(hi, 3)) == (0.112, 0.469)
    lo, hi = ev.wald(5, 20)
    assert (round(lo, 3), round(hi, 3)) == (0.060, 0.440)
    assert ev.wilson(0, 10)[0] == 0.0 and ev.wilson(10, 10)[1] == 1.0
    assert round(ev.stderr_lm_eval([1] * 5 + [0] * 15), 4) == 0.0993      # acc_stderr lm-eval (n−1)


def test_selisih_dan_mcnemar():
    d = ev.diff_ci(0.712, 0.704, 500)
    assert round(d["se"], 5) == 0.02876 and round(d["p"], 3) == 0.781
    assert (round(d["ci"][0] * 100, 2), round(d["ci"][1] * 100, 2)) == (-4.84, 6.44)
    d = ev.diff_ci(0.712, 0.704, 500, rho=0.5)
    assert round(d["se"], 6) == 0.020334
    for n, b, c, se, pm in [(500, 22, 18, 0.01266, 0.636), (10000, 440, 360, 0.00283, 0.005)]:
        a = [1] * b + [0] * c + [1] * (n - b - c)
        bb = [0] * b + [1] * c + [1] * (n - b - c)
        r = ev.paired_diff(a, bb)
        assert (r["b"], r["c"]) == (b, c)
        assert round(r["se"], 5) == se and round(r["p_mcnemar"], 3) == pm
    assert ev.mcnemar_p(0, 0) == 1.0 and round(ev.mcnemar_p(15, 5), 3) == 0.041


def test_ukuran_sampel_dan_mde():
    assert [ev.sample_size(0.70, 0.01, r) for r in (0.0, 0.3, 0.5, 0.7)] == [32644, 22851, 16323, 9795]
    assert [ev.sample_size(0.70, d) for d in (0.02, 0.05)] == [8077, 1248]
    assert round(ev.mde(0.7, 500) * 100, 2) == 8.12 and round(ev.mde(0.7, 500, 0.5) * 100, 2) == 5.74


def test_bootstrap_deterministik():
    v = [1] * 31 + [0] * 47
    assert ev.bootstrap_ci(v, 1000, 1) == ev.bootstrap_ci(v, 1000, 1)
    lo, hi = ev.bootstrap_ci(v, 1000, 1)
    assert lo < 31 / 78 < hi


def test_bahasa_mini_ngram_oracle():
    train = bm.stream(bm.corpus(20000, 1))
    test = [bm.encode(s) + [bm.EOS] for s in bm.corpus(2000, 2)]
    assert sum(map(len, test)) == 14229
    orc = ev.oracle_logprob_fn()
    assert round(ev.perplexity(orc, test), 4) == 2.9276
    assert math.exp(bm.entropy_rate()["nats"]) < ev.perplexity(orc, test)          # di atas lantai eksak
    items = ev.soal_bahasa_mini()
    assert len(items) == 78
    acc = {}
    for n in (2, 3, 4):
        m = ev.NGram(n).fit(train)
        acc[n] = ev.mc_accuracy(m.logprob_fn, items)
    assert [sum(acc[n][1]) for n in (2, 3, 4)] == [24, 31, 29]
    assert ev.mc_accuracy(orc, items)[0] == 1.0
    assert round(ev.paired_diff(acc[4][1], acc[3][1])["p_mcnemar"], 4) == 0.7905
    m3 = ev.NGram(3).fit(train)
    assert round(ev.perplexity(m3.logprob_fn, test), 4) == 3.5888                  # aliran
    assert round(ev.perplexity(m3.logprob_fn, test, context_len=0), 4) == 4.7509   # riwayat </s></s> (cara R40)


def test_evaluate_kartu_hasil():
    train = bm.stream(bm.corpus(5000, 1))
    m = ev.NGram(2).fit(train)
    items = ev.soal_bahasa_mini()[:18]
    res = ev.evaluate(m, [{"nama": "pg", "jenis": "mc", "items": items}], seed=3)["pg"]
    assert set(res) >= {"acc", "k", "n", "wilson", "wald", "stderr", "bootstrap", "per_item", "per_kategori", "ece"}
    assert res["n"] == 18 and 0.0 <= res["ece"] <= 1.0
    with pytest.raises(ValueError):
        ev.evaluate(m, [{"nama": "x", "jenis": "aneh"}])


def test_smoke_gpt_mini_acak():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(4)
    from llm_mini.model import CONFIGS, GPT
    torch.manual_seed(0)
    model = GPT(dataclasses.replace(CONFIGS["mini"]))      # BERBOBOT ACAK, tidak dilatih
    fn = ev.gpt_logprob_fn(model)
    test = [bm.encode(s) + [bm.EOS] for s in bm.corpus(150, 2)]
    ppl = ev.perplexity(fn, test)
    print(f"PPL GPT mini acak = {ppl:.2f} (V = {model.config.vocab_size})")
    assert 70 < ppl < 110                                  # ≈ ukuran vocab: model acak hampir seragam
    acc, per = ev.mc_accuracy(fn, ev.soal_bahasa_mini())
    print(f"akurasi pilihan ganda GPT acak = {acc:.4f}")
    assert 0.0 <= acc <= 0.6
