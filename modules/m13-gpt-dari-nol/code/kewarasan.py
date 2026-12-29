"""kewarasan.py — pemeriksaan kewarasan sebelum melatih GPT: jumlah parameter, loss awal ≈ ln V + σ²/2, smoke test
20 langkah (tiga seed), overfit satu batch, akumulasi gradien = batch besar, dan checkpoint pulang-pergi.

Tingkat verifikasi: [smoke] — model mainan (8.256 parameter) dan data Bahasa Mini, total < 60 detik di CPU.
Ini BUKAN training sungguhan: yang dibuktikan hanya bahwa kode benar secara mekanis (CURRICULUM §5).
Modul: M13 GPT dari nol, bagian s-sanity-check. Jalankan dari folder modules/m13-gpt-dari-nol/code/:
    python kewarasan.py
"""
import dataclasses
import io
import math
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "project"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llm_mini.model import CONFIGS, GPT, GPTConfig  # noqa: E402
from llm_mini.prepare_mini import prepare  # noqa: E402
from llm_mini.train import get_batch  # noqa: E402

torch.set_num_threads(4)


def main():
    t_all = time.perf_counter()
    # 1) jumlah parameter dari rumus = numel() (GPT-2 small dibangun di perangkat 'meta': tanpa memori, tanpa waktu)
    with torch.device("meta"):
        n_gpt2 = GPT(CONFIGS["gpt2-small"]).num_params()
    print("parameter:", {k: GPT(CONFIGS[k]).num_params() for k in ("smoke", "mini", "stories260k")}, "| gpt2-small", n_gpt2)

    # 2) loss awal model acak (1 blok, token acak): ln V + σ²/2 dengan σ ≈ 0,02·√d
    for d, V in ((16, 88), (64, 512), (768, 50257)):
        torch.manual_seed(0)
        m = GPT(GPTConfig(vocab_size=V, block_size=64, n_layer=1, n_head=4 if d >= 32 else 2, n_embd=d))
        x, y = torch.randint(0, V, (8, 64)), torch.randint(0, V, (8, 64))
        with torch.inference_mode():
            lg, loss = m(x, y)
        s = float(lg.std())
        print(f"d={d:<3} V={V:<5} lnV {math.log(V):.4f} | std logit {s:.4f} (0,02*sqrt(d) = {0.02 * math.sqrt(d):.4f})"
              f" | lnV+s^2/2 {math.log(V) + s * s / 2:.4f} | loss terukur {float(loss):.4f}")
        del m

    # 3) smoke test: konfigurasi smoke, 20 langkah, B 16, T 16, AdamW lr 1e-2, clip 1,0
    tmp = tempfile.mkdtemp()
    prepare(tmp)
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        m = GPT(CONFIGS["smoke"])
        opt = m.configure_optimizers(weight_decay=0.1, learning_rate=1e-2)
        t0, losses = time.perf_counter(), []
        for _ in range(20):
            x, y = get_batch("train", tmp, 16, 16, generator=g)
            _, loss = m(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        print(f"smoke seed {seed}: loss {losses[0]:.4f} -> {losses[-1]:.4f} | {time.perf_counter() - t0:.2f} s")

    # 4) overfit satu batch tetap (B 4, T 16, lr 1e-2, tanpa weight decay): harus bisa dihafal
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = GPT(CONFIGS["smoke"])
    opt = m.configure_optimizers(weight_decay=0.0, learning_rate=1e-2)
    x, y = get_batch("train", tmp, 4, 16, generator=g)
    t0, jejak = time.perf_counter(), []
    for step in range(300):
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0, 25, 50, 100, 150, 299):
            jejak.append(f"{step}:{loss.item():.4f}")
    print("overfit satu batch:", " ".join(jejak), f"| {time.perf_counter() - t0:.2f} s")

    # 5) akumulasi gradien: 4 micro-batch × 4 = satu batch 16, asal loss tiap micro-batch dibagi K
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(5)
    m = GPT(CONFIGS["smoke"])
    xb, yb = get_batch("train", tmp, 16, 16, generator=g)

    def grad(fn):
        m.zero_grad()
        fn()
        return torch.cat([p.grad.flatten() for p in m.parameters()]).clone()

    besar = grad(lambda: m(xb, yb)[1].backward())
    akum = grad(lambda: [(m(xb[k * 4:(k + 1) * 4], yb[k * 4:(k + 1) * 4])[1] / 4).backward() for k in range(4)])
    tanpa = grad(lambda: [m(xb[k * 4:(k + 1) * 4], yb[k * 4:(k + 1) * 4])[1].backward() for k in range(4)])
    print(f"akumulasi: max|g_besar - g_akum| {float((besar - akum).abs().max()):.1e} | "
          f"tanpa dibagi K: norma {float(tanpa.norm() / besar.norm()):.4f}x")

    # 6) checkpoint pulang-pergi dengan torch.load default (weights_only=True)
    ck = {"model": m.state_dict(), "model_args": dataclasses.asdict(m.config), "iter_num": 20, "best_val_loss": 3.1}
    buf = io.BytesIO()
    torch.save(ck, buf)
    buf.seek(0)
    ck2 = torch.load(buf, map_location="cpu")
    m2 = GPT(GPTConfig(**ck2["model_args"]))
    m2.load_state_dict(ck2["model"])
    print(f"checkpoint dict: dimuat ok | kunci state_dict {len(ck2['model'])} | wte & lm_head dua kunci: "
          f"{'lm_head.weight' in ck2['model'] and 'transformer.wte.weight' in ck2['model']} | tying tetap: "
          f"{m2.lm_head.weight.data_ptr() == m2.transformer.wte.weight.data_ptr()}")
    buf = io.BytesIO()
    torch.save({"model": m.state_dict(), "config": m.config}, buf)     # objek dataclass → ditolak weights_only
    buf.seek(0)
    try:
        torch.load(buf, map_location="cpu")
        print("checkpoint dataclass: dimuat?!")
    except Exception as e:
        print("checkpoint dataclass:", type(e).__name__ + ":", str(e).splitlines()[0][:60])
    print(f"total {time.perf_counter() - t_all:.1f} detik (data: {np.memmap(Path(tmp) / 'train.bin', dtype=np.uint16, mode='r').size} token)")


if __name__ == "__main__":
    main()
