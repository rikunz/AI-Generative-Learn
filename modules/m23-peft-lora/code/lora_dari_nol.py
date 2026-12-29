r"""LoRA dari nol (project/llm_mini/lora.py) pada GPT mini kursus: B = 0, gradien, beberapa langkah, merge/unmerge.

Modul M23 · rancangan: research/R23-peft-lora.md §4.2, latihan 2. Tingkat verifikasi: [smoke] — 20 langkah AdamW pada
SATU batch acak (4 × 32 token) model 29.312 parameter; ±5 detik CPU. Uji kode, bukan training.

Pemakaian (dari folder modules/m23-peft-lora/code/):  python lora_dari_nol.py
"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "project"))

import torch  # noqa: E402

from llm_mini.lora import LoRALinear, apply_lora, count_params, lora_parameters, merge_lora  # noqa: E402
from llm_mini.model import GPT, GPTConfig  # noqa: E402

torch.set_num_threads(4)
t0 = time.time()
for style in ("gpt2", "llama"):
    cfg = GPTConfig(vocab_size=88, block_size=32, n_layer=2, n_head=2, n_embd=32, style=style, bias=(style == "gpt2"))
    torch.manual_seed(0)
    base = GPT(cfg).eval()
    g = torch.Generator().manual_seed(0)
    idx, tgt = torch.randint(0, 88, (4, 32), generator=g), torch.randint(0, 88, (4, 32), generator=g)
    with torch.no_grad():
        ref = base(idx)[0]
    for r in (1, 4, 8):
        torch.manual_seed(1)                                   # seed sebelum memasang adapter: A diacak saat dipasang
        m = apply_lora(copy.deepcopy(base), r=r, alpha=2 * r)
        tr, tot = count_params(m)
        lora = [mod for mod in m.modules() if isinstance(mod, LoRALinear)]
        with torch.no_grad():
            d0 = (m(idx)[0] - ref).abs().max().item()
        opt = torch.optim.AdamW(lora_parameters(m), lr=1e-2, weight_decay=0.0)
        m.train(); losses = []
        for step in range(20):
            _, loss = m(idx, tgt)
            opt.zero_grad(); loss.backward()
            if step == 0:
                gA = max(mod.A.grad.abs().max().item() for mod in lora)
                gB = min(mod.B.grad.abs().max().item() for mod in lora)
                frozen = sum(1 for _, p in m.named_parameters() if not p.requires_grad and p.grad is not None)
            opt.step(); losses.append(loss.item())
        m.eval()
        with torch.no_grad():
            la = m(idx)[0]
            W0 = [mod.base.weight.detach().clone() for mod in lora]
            for mod in lora: mod.merge()
            lb = m(idx)[0]
            for mod in lora: mod.unmerge()
            werr = max((mod.base.weight - w).abs().max().item() for mod, w in zip(lora, W0))
            lm = merge_lora(copy.deepcopy(m))(idx)[0]
        print(f"{style} r={r}: terlatih={tr} total={tot} ({100 * tr / tot:.2f}%) · lapis LoRA={len(lora)} · "
              f"init max|Δlogit|={d0:.1e} · langkah 1: max|∂L/∂A|={gA:.1e}, min max|∂L/∂B|={gB:.1e}, beku bergradien={frozen} · "
              f"loss {losses[0]:.4f}→{losses[-1]:.4f} · merge vs adapter={(lb - la).abs().max().item():.1e} · "
              f"merge_lora={(lm - la).abs().max().item():.1e} · galat W unmerge={werr:.1e}")
print(f"total {time.time() - t0:.1f} detik")
