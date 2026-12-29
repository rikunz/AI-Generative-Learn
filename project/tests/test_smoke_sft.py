"""Smoke test SFT: label −100 di luar jawaban asisten, pergeseran satu posisi, resize vocab, loss asisten turun (< 60 detik CPU).

Pemilik: M22 Instruction tuning & chat (modules/m22-instruction-tuning/) · rancangan: research/R22-instruction-tuning.md §4.3, §7.3.
Tingkat verifikasi: [smoke]. Batas: ≤ 60 detik di CPU, model mainan saja (CURRICULUM §5). Bisa dijalankan dengan pytest
(dari folder project/: python -m pytest -q tests/test_smoke_sft.py) atau langsung dengan python.

Yang dibuktikan: format percakapan v1 sesuai vektor uji, label tergeser benar, tabel embedding tumbuh 3·d tanpa mengubah baris
lama, GPT.forward menerima label −100, dan SFT menurunkan loss asisten. Yang TIDAK dibuktikan: model generalisasi atau
hyperparameter bagus (soal uji dan latih berasal dari bahasa yang sama dan sangat kecil).
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project/ (bila dijalankan langsung)

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from llm_mini import sft as S  # noqa: E402
from llm_mini.chat_template import (AKHIR, ASISTEN, IGNORE_INDEX, USER, labels_from, portion, qa_messages,  # noqa: E402
                                    render, render_mini)
from llm_mini.model import CONFIGS, GPT  # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))


def test_render_and_mask():
    c = qa_messages(5, 22)
    ids, roles, mask = render_mini(c[2])
    assert ids == [88, 4, 55, 19, 2, 85, 68, 55, 19, 3, 89, 4, 2, 90]            # R22 §7.3 vektor 1
    assert mask == [0] * 11 + [1, 1, 1] and roles[-1] == "akhir"
    assert render_mini(c[0])[0] == [88, 81, 5, 86, 3, 89, 81, 5, 78, 17, 2, 90]   # vektor 2
    assert sum(render_mini(c[4])[2][1:]) == 8 and len(render_mini(c[4])[0]) == 17  # vektor 3: 8/16
    ids, labels = render(c[2])
    assert labels == [IGNORE_INDEX] * 11 + [4, 2, 90]
    p = portion(qa_messages(1000, 7))
    assert (p["targets"], p["trained"]) == (17319, 7148)                          # vektor 4: 41,27%
    assert portion(qa_messages(1000, 7), train_on_all=True)["trained"] == 17319
    gen = render_mini(c[2][:1], add_generation_prompt=True)[0]
    assert gen[0] == USER and gen[-1] == ASISTEN                                 # generation prompt = <|asisten|>
    no_end = render_mini(c[2], train_end_token=False)[2]
    assert no_end[-1] == 0 and sum(no_end) == 2                                  # jebakan: <|akhir|> di luar mask


def test_shifted_labels():
    convs = qa_messages(8, 22)
    x, y, n_trunc = S.collate(convs, T=32)
    assert x.shape == y.shape == (8, 32) and n_trunc == 0
    ids, _, mask = render_mini(convs[2])
    lab = labels_from(ids, mask)
    assert y[2, :len(ids) - 1].tolist() == lab[1:]                               # x[t] memprediksi label token t+1
    assert x[2, :len(ids) - 1].tolist() == ids[:-1]
    assert (y[2, len(ids) - 1:] == IGNORE_INDEX).all()                           # padding tidak dilatih
    assert y[2, len(ids) - 2].item() == AKHIR                                    # target terakhir = token akhir giliran


def test_resize_vocab():
    torch.manual_seed(0)
    m = GPT(CONFIGS["mini"])
    assert m.num_params() == 29312
    old = m.transformer.wte.weight.data.clone()
    S.resize_vocab(m, 91)
    assert m.num_params() == 29312 + 3 * 32 == 29408                             # +k·d (embedding terikat)
    assert torch.equal(m.transformer.wte.weight.data[:88], old)                  # baris lama utuh
    assert torch.allclose(m.transformer.wte.weight.data[88], old.mean(0))        # baris baru = rata-rata
    assert m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr()    # tying tetap
    logits, _ = m(torch.zeros(1, 4, dtype=torch.long))
    assert logits.shape == (1, 4, 91)
    with pytest.raises(ValueError):
        S.resize_vocab(m, 80)                                                    # tidak boleh memangkas


def test_ignore_index_minus100():
    torch.manual_seed(0)
    m = GPT(CONFIGS["mini"])
    S.resize_vocab(m, 91)
    x, y, _ = S.collate(qa_messages(4, 22), T=32)
    logits, loss = m(x, y)                                                       # GPT.forward: ignore_index=-100
    keep = y != IGNORE_INDEX
    manual = F.cross_entropy(logits[keep], y[keep])
    assert torch.allclose(loss, manual, atol=1e-6)
    assert abs(loss.item() - math.log(91)) < 0.5                                 # model acak: ≈ ln V
    with pytest.raises(IndexError):                                              # jebakan konvensi −1 (gaya nanoGPT lama)
        F.cross_entropy(torch.zeros(2, 5), torch.tensor([1, -100]), ignore_index=-1)


def test_assistant_loss_decreases():
    t0 = time.time()
    S.train_on_all, S.train_end_token = False, True
    r = S.run(seed=0, pre_iters=300, sft_iters=300)
    assert r["params_pre"] == 29312 and r["params_post"] == 29408
    assert r["before"]["loss_asisten"] > math.log(91)                            # token baru belum bermakna
    assert r["after"]["loss_asisten"] < 0.5 * r["before"]["loss_asisten"]
    assert r["after"]["exact_match"] > r["before"]["exact_match"]
    assert r["after"]["berhenti"] > 0.9                                          # <|akhir|> dilatih → model berhenti
    assert time.time() - t0 < 60


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("LULUS", name)
    print(f"total {time.time() - t0:.2f} dtk")
