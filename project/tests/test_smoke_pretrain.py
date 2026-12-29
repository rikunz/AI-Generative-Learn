"""Smoke test pretraining: loss awal ≈ ln V; loss turun dalam ≤ 60 detik pada preset smoke (8.256 parameter).

Pemilik: M13 GPT dari nol (modules/m13-gpt-dari-nol/) · rancangan: research/R13-gpt-dari-nol.md §4.8, §9.3.
Tingkat verifikasi: [smoke]. Batas: ≤ 60 detik di CPU, model mainan saja (CURRICULUM §5). Bisa dijalankan dengan
pytest (dari folder project/: python -m pytest -q tests/test_smoke_pretrain.py) atau langsung dengan python.

Yang dibuktikan: kode berjalan ujung ke ujung, shape cocok, gradien mengalir, optimizer menurunkan loss, KV cache tidak
mengubah keluaran. Yang TIDAK dibuktikan: hyperparameter bagus, model mencapai loss rendah, atau kode cepat di GPU.
"""
import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project/ (bila dijalankan langsung)

import torch  # noqa: E402

from llm_mini import bahasa_mini as bm  # noqa: E402
from llm_mini.model import CONFIGS, GPT  # noqa: E402
from llm_mini.sample import sample, sample_kv  # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))
V = len(bm.VOCAB)          # 88
EOS = bm.EOS               # 1


def _data():
    return torch.tensor(bm.stream(bm.corpus(2000, 1)), dtype=torch.long)    # aliran '… </s>' tanpa <s>


def _batch(data, B, T, g):
    ix = torch.randint(len(data) - T, (B,), generator=g)
    return torch.stack([data[i:i + T] for i in ix]), torch.stack([data[i + 1:i + 1 + T] for i in ix])


def test_param_count():
    assert GPT(CONFIGS["smoke"]).num_params() == 8256
    assert GPT(CONFIGS["mini"]).num_params() == 29312
    assert GPT(CONFIGS["stories260k"]).num_params() == 260032


def test_shift_by_one():
    x, y = _batch(_data(), 4, 16, torch.Generator().manual_seed(0))
    assert torch.equal(y[:, :-1], x[:, 1:])                         # target = input digeser satu


def test_initial_loss_near_lnV():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = GPT(CONFIGS["smoke"])
    x, y = _batch(_data(), 16, 16, g)
    with torch.no_grad():
        logits, loss = m(x, y)
    assert logits.shape == (16, 16, V)
    assert abs(loss.item() - math.log(V)) < 0.1, loss.item()


def test_loss_decreases_20_steps():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    data, m = _data(), GPT(CONFIGS["smoke"])
    opt = m.configure_optimizers(weight_decay=0.1, learning_rate=1e-2)
    losses, t0 = [], time.time()
    for _ in range(20):
        x, y = _batch(data, 16, 16, g)
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-5:]) / 5 < losses[0] - 0.5, losses
    assert time.time() - t0 < 60


def test_train_function_smoke():
    from llm_mini import train as tr
    with tempfile.TemporaryDirectory() as d:
        old = (tr.warmup_iters, tr.eval_iters)
        tr.warmup_iters, tr.eval_iters = 2, 8
        try:
            res = tr.train("smoke", data_dir=os.path.join(d, "data"), out_dir=os.path.join(d, "out"), max_iters=20,
                           batch_size=16, learning_rate=1e-2, eval_interval=10, seed=0)
        finally:
            tr.warmup_iters, tr.eval_iters = old
        assert res["val_loss"] < math.log(V) - 0.5, res
        ck = torch.load(res["ckpt"], map_location="cpu")              # default weights_only=True harus lolos
        assert sorted(ck) == ["best_val_loss", "iter_num", "model", "model_args", "optimizer"]
        m = GPT(type(CONFIGS["smoke"])(**ck["model_args"]))
        m.load_state_dict(ck["model"])
        assert m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr()   # weight tying tetap utuh


def test_kv_cache_identical():
    torch.manual_seed(0)
    m = GPT(CONFIGS["smoke"]).eval()
    idx = torch.tensor([[EOS]])
    a = sample(m, idx, 15, temperature=0)
    b = sample_kv(m, idx, 15, temperature=0)
    assert torch.equal(a, b)
    with torch.no_grad():                                             # logit: sama sampai pembulatan float32
        full, _ = m(a[:, :-1])
        cache = m.new_cache()
        step = torch.cat([m(a[:, t:t + 1], cache=cache)[0] for t in range(a.size(1) - 1)], dim=1)
    assert (full - step).abs().max().item() < 1e-4


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("LULUS", name)
    print(f"total {time.time() - t0:.2f} dtk")
