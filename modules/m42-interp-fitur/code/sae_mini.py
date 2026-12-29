r"""SAE mini pada aktivasi nyata stories260K: project/llm_mini/sae.py + hooks.py (M41), korpus260k (M01).

Tingkat verifikasi: [smoke] — SAE 33.088 parameter, 300 langkah Adam (bawaan), < 30 dtk total di CPU termasuk
penangkapan aktivasi. Ini smoke test kode, bukan training sungguhan (CURRICULUM §5); angka 1.500 langkah di halaman
adalah keluaran `python code/sae_mini.py --langkah 1500` (juga dicocokkan dengan lab browser dan rekaman R42 §2.3).

Langkah: (1) tangkap resid_pre[3] (residual yang masuk blok 3) untuk cerita 0–199 (latih) dan 200–239 (evaluasi),
posisi BOS dibuang; (2) normalkan agar rata-rata ‖x‖ = √64; (3) latih SAE TopK-8 64 → 256; (4) ukur FVU, L0, latent
mati, norma kolom decoder; (5) sisipkan rekonstruksi ke forward model dan hitung "loss yang dipulihkan".

    python code/sae_mini.py                 # dari folder modules/m42-interp-fitur/
    python code/sae_mini.py --langkah 1500  # masih < 60 dtk
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "project"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import s260k as S  # noqa: E402
from llm_mini import hooks  # noqa: E402
from llm_mini.model import GPT  # noqa: E402
from llm_mini.sae import SAE, collect_activations, dead_latents, fvu  # noqa: E402

LAPIS = 3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--langkah", type=int, default=300)
    ap.add_argument("--kamus", type=int, default=256)
    ap.add_argument("--topk", type=int, default=8)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    t0 = time.time()
    model = GPT.from_llama2c(S.bin_path()).eval()
    cerita = S.korpus260k()
    ids = [torch.tensor([S.encode(c)]) for c in cerita[:240]]
    Xtr = collect_activations(model, ids[:200], LAPIS)                  # (N, 64), tanpa BOS
    Xev = collect_activations(model, ids[200:240], LAPIS)
    skala = 64 ** 0.5 / Xtr.norm(dim=1).mean()
    print(f"aktivasi resid_pre[{LAPIS}]: latih {tuple(Xtr.shape)}, evaluasi {tuple(Xev.shape)}; rata-rata ‖x‖ mentah "
          f"{Xtr.norm(dim=1).mean():.4f} → skala {skala:.5f} | {time.time() - t0:.1f} dtk")
    Xtr, Xev = Xtr * skala, Xev * skala

    sae = SAE(64, a.kamus, mode="topk", topk=a.topk, seed=0)
    sae.b_d.data = Xtr.mean(0).clone()
    print(f"parameter SAE: {sum(p.numel() for p in sae.parameters()):,} | awal FVU eval {fvu(sae, Xev):.4f} | "
          f"mati {len(dead_latents(sae, Xev))}")
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    t1 = time.time()
    for step in range(1, a.langkah + 1):
        xb = Xtr[torch.randint(0, Xtr.shape[0], (128,))]
        _, _, loss, info = sae(xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()                                         # SESUDAH opt.step()
        if step in (1, 100, 300, 750, 1500) and step <= a.langkah:
            print(f"langkah {step}: loss {loss.item():.4f} | L0 {info['l0']:.1f}")
    nrm = sae.W_d.norm(dim=0)
    print(f"akhir FVU eval {fvu(sae, Xev):.4f} | mati {len(dead_latents(sae, Xev))} | {time.time() - t1:.1f} dtk latih")
    print(f"norma kolom W_d (min, maks): {nrm.min().item():.8f} {nrm.max().item():.8f}")

    # ---- loss yang dipulihkan: ganti resid_pre[3] (posisi ≥ 1) dengan rekonstruksi SAE / nol / rata-rata
    rata = (Xtr.mean(0) / skala)

    def sisip(fungsi):
        def f(t, name):
            t = t.clone()
            t[:, 1:] = fungsi(t[:, 1:])
            return t
        return {f"blocks.{LAPIS}.hook_resid_pre": f}

    varian = {
        "bersih": None,
        "sisip SAE": sisip(lambda x: sae.decode(sae.encode(x * skala)) / skala),
        "ablasi rata-rata": sisip(lambda x: rata.expand_as(x)),
        "ablasi nol": sisip(lambda x: torch.zeros_like(x)),
    }
    ce = {}
    with torch.no_grad():
        for nama, fw in varian.items():
            tot, n = 0.0, 0
            for idx in ids[200:220]:
                lg = model(idx)[0] if fw is None else hooks.run_with_hooks(model, idx, fw)
                tot += F.cross_entropy(lg[0, :-1], idx[0, 1:], reduction="sum").item()
                n += idx.shape[1] - 1
            ce[nama] = tot / n
    print("CE nat/token (20 cerita evaluasi):", {k: round(v, 4) for k, v in ce.items()})
    pul = lambda ab: (ce[ab] - ce["sisip SAE"]) / (ce[ab] - ce["bersih"])  # noqa: E731
    print(f"loss dipulihkan: {pul('ablasi nol'):.3f} (vs ablasi nol), {pul('ablasi rata-rata'):.3f} (vs ablasi rata-rata)"
          f" | total {time.time() - t0:.1f} dtk")


if __name__ == "__main__":
    main()
