"""test_generate.py — uji project/llm_mini/generate.py (milik M26) pada model stories260K, < 60 detik di CPU.

Tingkat verifikasi: [dijalankan]. Jalankan dari folder modules/m26-decoding-sampling/code/:
    python test_generate.py            # atau: python -m pytest -q test_generate.py
Yang diuji: (1) process_logits = warper transformers pada logit nyata; (2) vektor 8 token; (3) enam vektor paritas
R26 §7.1 (identik dengan LM JavaScript di browser); (4) kekangan K1/K2/K3; (5) distribusi keluaran speculative = p;
(6) greedy speculative = greedy; (7) kasus tepi (T = 0, semua token termask).
Disimpan di code/ karena project/tests/ bukan milik M26; orchestrator boleh memindahkannya.
"""
import time

import numpy as np

import m26_util as U

_CACHE = {}


def _setup():
    if not _CACHE:
        _CACHE["vocab"], _CACHE["scores"] = U.muat_tok()
        _CACHE["m"] = U.muat_gpt()
    return _CACHE["vocab"], _CACHE["scores"], _CACHE["m"]


def test_process_sama_dengan_transformers():
    import torch
    from transformers import (LogitsProcessorList, MinPLogitsWarper, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
                              TopKLogitsWarper, TopPLogitsWarper)

    from llm_mini.generate import process_logits
    vocab, scores, m = _setup()
    worst = 0.0
    for prompt in ["Once upon a time", "Lily and Ben were", "Tom had a red ball"]:
        ids = U.encode(prompt, vocab, scores)
        z = torch.tensor(U.logit_akhir(m, ids), dtype=torch.float32)
        for (T, k, p, mp, rep) in [(0.7, 50, 0.9, 0.0, 1.0), (1.3, 0, 0.95, 0.05, 1.3), (1.0, 20, 1.0, 0.1, 1.0), (0.5, 0, 0.5, 0.0, 1.1)]:
            a = process_logits(z, ids, temperature=T, top_k=k, top_p=p, min_p=mp, repetition_penalty=rep).numpy()
            L = ([RepetitionPenaltyLogitsProcessor(rep)] if rep != 1.0 else []) + ([TemperatureLogitsWarper(T)] if T != 1.0 else []) \
                + ([TopKLogitsWarper(k)] if k else []) + ([TopPLogitsWarper(p)] if p < 1.0 else []) + ([MinPLogitsWarper(mp)] if mp else [])
            b = torch.softmax(LogitsProcessorList(L)(torch.tensor([ids]), z[None].clone()), -1)[0].double().numpy()
            assert int((a > 0).sum()) == int((b > 0).sum()), (prompt, T, k, p, mp, rep)
            worst = max(worst, float(np.abs(a - b).max()))
    assert worst < 1e-6, worst
    return f"12 setelan, token tersisa sama, selisih maks {worst:.1e}"


def test_delapan_token():
    import torch

    from llm_mini.generate import process_logits
    z8 = torch.tensor([14.06, 13.48, 12.52, 12.41, 11.99, 11.38, 11.34, 10.97])
    p = process_logits(z8, [], temperature=0.7, top_k=5, top_p=0.8)
    assert abs(float(p[0]) - 0.6961) < 5e-5 and abs(float(p[1]) - 0.3039) < 5e-5 and int((p > 0).sum()) == 2
    return f"[{float(p[0]):.4f}; {float(p[1]):.4f}]"


def test_paritas_js():
    import torch

    from llm_mini.generate import generate
    from llm_mini.rng import Rng
    vocab, scores, m = _setup()
    V26 = [("Once upon a time", 1948, dict(temperature=1.0), [432, 383, 286, 261, 268, 420, 327, 416, 280, 294]),
           ("Once upon a time", 1948, dict(temperature=0.8, top_k=20), [432, 383, 286, 261, 268, 420, 327, 416, 298, 315]),
           ("Once upon a time", 7, dict(temperature=1.0, top_p=0.9), [432, 383, 286, 261, 376, 298, 315, 421, 395, 317]),
           ("Lily and Ben were", 42, dict(temperature=1.2, min_p=0.1), [337, 299, 335, 265, 315, 267, 422, 419, 426, 342]),
           ("Lily and Ben were", 1, dict(temperature=0), [337, 299, 322, 265, 282, 295, 433, 426, 342, 397]),
           ("Tom had a red ball", 3, dict(temperature=0.7, top_k=40, top_p=0.95, min_p=0.05, repetition_penalty=1.1),
            [426, 346, 397, 355, 267, 337, 335, 345, 267, 422])]
    for prompt, seed, kw, exp in V26:
        r = generate(m, torch.tensor([U.encode(prompt, vocab, scores)]), max_new_tokens=40, rng=Rng(seed), stop_ids=(1,), **kw)
        assert r["new_ids"][:10] == exp, (prompt, seed, r["new_ids"][:10])
    teks = U.decode(vocab, generate(m, torch.tensor([U.encode("Once upon a time", vocab, scores)]), max_new_tokens=40, rng=Rng(1948),
                                    stop_ids=(1,), temperature=1.0)["new_ids"], prev=378)
    assert teks.startswith(", there was a brown cat named Tiny. Tiny loved to eat golf."), teks
    return "6/6 vektor, 10 ID pertama identik"


def test_kekangan():
    import torch

    from llm_mini.generate import DFAConstraint, dfa_pilihan, dfa_struktur, dfa_tanggal, generate, token_strings_llama2c
    vocab, scores, m = _setup()
    ts = token_strings_llama2c(vocab)
    exp = {"K1": " green.", "K2": "30-05-2000", "K3": '{"nama": "Yes", "umur": 30}'}
    for name, (tr, fin), prompt in [("K1", dfa_pilihan(), "Lily's favorite color was"), ("K2", dfa_tanggal(), "The party was on"),
                                    ("K3", dfa_struktur(), "Lily was five years old. Her data:")]:
        con = DFAConstraint(tr, fin, ts)
        r = generate(m, torch.tensor([U.encode(prompt, vocab, scores)]), max_new_tokens=40, temperature=0, stop_ids=(1,), constraint=con)
        teks = "".join(ts[t] for t in r["new_ids"])
        assert teks == exp[name] and con.is_final(r["state"]), (name, teks)
    return "K1 ' green.' · K2 30-05-2000 · K3 {\"nama\": \"Yes\", \"umur\": 30}"


def test_speculative_eksak():
    from llm_mini.generate import speculative_step_distribution
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        V = int(rng.integers(2, 40))
        p, q = rng.dirichlet(np.ones(V)), rng.dirichlet(np.ones(V) * 0.5)
        worst = max(worst, float(np.abs(speculative_step_distribution(p, q).numpy() - p).max()))
    assert worst < 1e-12, worst
    return f"200 pasangan (p, q) acak, selisih maks {worst:.1e}"


def test_greedy_speculative_sama():
    import torch

    from llm_mini.generate import generate, speculative_generate
    from speculative_sim import muat_draft
    vocab, scores, m = _setup()
    draft_q, _, _ = muat_draft()
    ids = U.encode("Once upon a time", vocab, scores)
    a, st = speculative_generate(m, draft_q, ids, k=4, greedy=True, max_new_tokens=60)
    b = generate(m, torch.tensor([ids]), max_new_tokens=64, temperature=0)["ids"]
    assert a[len(ids):len(ids) + 60] == b[len(ids):len(ids) + 60]
    return f"identik untuk 60 token; {st['tokens_per_verify']:.3f} token per verifikasi"


def test_kasus_tepi():
    import torch

    from llm_mini.generate import pick, process_logits
    z = torch.tensor([1.0, 3.0, 3.0, -2.0])
    p0 = process_logits(z, [], temperature=0)
    assert p0.tolist() == [0.0, 1.0, 0.0, 0.0]                        # seri → indeks terkecil
    assert abs(float(process_logits(torch.tensor([-2.0, 0.0]), [0], repetition_penalty=2.0)[0])
               - float(torch.softmax(torch.tensor([-4.0, 0.0], dtype=torch.float64), 0)[0])) < 1e-12
    assert pick(np.array([0.0, 0.5, 0.0, 0.5]), 0.0) == 1             # u = 0 tidak memilih token berpeluang nol
    try:
        process_logits(z, [], mask=[0, 0, 0, 0])
        raise AssertionError("harus gagal")
    except ValueError:
        pass
    return "T = 0, logit negatif × θ, u = 0, semua termask → ValueError"


if __name__ == "__main__":
    t0 = time.time()
    tests = [test_process_sama_dengan_transformers, test_delapan_token, test_paritas_js, test_kekangan, test_speculative_eksak,
             test_greedy_speculative_sama, test_kasus_tepi]
    for t in tests:
        print(f"LOLOS {t.__name__}: {t()}")
    print(f"{len(tests)}/{len(tests)} lolos dalam {time.time() - t0:.1f} s")
