"""ablasi_cpu.py — ablasi 40 head stories260K dengan tiga pembanding (nol, rata-rata, resample) dan dua metrik.

Tingkat verifikasi: [dijalankan] inferensi CPU, ±10–30 detik. Modul M41, bagian s-ablasi (latar heatmap Lab 41.4).
Jalankan dari folder modules/m41-interp-dasar/code/:
    python ablasi_cpu.py                       # ringkasan tiga mode + metrik she/he + kombinasi head
    python ablasi_cpu.py --json out/ablasi.json
Metrik 1: loss korpus uji (8 cerita, 1.281 prediksi). Metrik 2: LD = logit(" she") − logit(" he") di posisi akhir
"Lily was very happy because". Rata-rata = z head atas semua posisi 8 cerita (termasuk BOS). Resample = z head yang
sama dari run bersih cerita (i + 4) mod 8, posisi p mod panjang sumber (R41 §2.5).
"""
import argparse
import json
import time

import numpy as np
import torch

from m41_umum import KORPUS, LD, muat, nll
from llm_mini import hooks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    M, tok = muat()
    L, H = M.config.n_layer, M.config.n_head
    IDS = [torch.tensor([tok.encode(c)]) for c in KORPUS]
    caches = [hooks.run_with_cache(M, x, names=[f"blocks.{l}.attn.hook_z" for l in range(L)])[1] for x in IDS]
    zmean = {l: torch.cat([c[f"blocks.{l}.attn.hook_z"][0] for c in caches], 0).mean(0) for l in range(L)}   # (H, hd)

    def loss_korpus(buat_fwd=None):
        tot = n = 0.0
        for si, x in enumerate(IDS):
            lg = hooks.run_with_hooks(M, x, buat_fwd(si) if buat_fwd else {})
            v = nll(lg, x[0].tolist())
            tot += float(v.sum()); n += len(v)
        return tot / n

    dasar = loss_korpus()
    print(f"loss korpus bersih {dasar:.5f} nat/token ({sum(x.shape[1] for x in IDS)} token, "
          f"{sum(x.shape[1] - 1 for x in IDS)} prediksi)")
    print("zmean lapis 4 head 2:", [round(float(v), 6) for v in zmean[4][2]])
    hasil = {"zero": {}, "mean": {}, "resample": {}}
    for l in range(L):
        nm = f"blocks.{l}.attn.hook_z"
        for h in range(H):
            hasil["zero"][f"{l}.{h}"] = loss_korpus(lambda si: {nm: hooks.ablate_head(h, "zero")}) - dasar
            hasil["mean"][f"{l}.{h}"] = loss_korpus(lambda si: {nm: hooks.ablate_head(h, "mean", mean=zmean[l][h])}) - dasar
            hasil["resample"][f"{l}.{h}"] = loss_korpus(
                lambda si: {nm: hooks.ablate_head(h, "resample", source=caches[(si + 4) % 8][nm])}) - dasar
    for mode, v in hasil.items():
        arr = np.array(list(v.values()))
        top = sorted(v.items(), key=lambda kv: -kv[1])[:3]
        print(f"ABLASI {mode:>8}: median {np.median(arr):.4f} | Δ < 0,01: {(arr < 0.01).sum()}/40 | maks {arr.max():.4f} | "
              f"tiga teratas {[(k, round(x, 4)) for k, x in top]}")
    print("head 0.1 (nol, rata-rata, resample):", [round(hasil[m]["0.1"], 5) for m in ("zero", "mean", "resample")])
    lapis = {}
    for l in range(L):
        for k in ("hook_attn_out", "hook_mlp_out"):
            nm = f"blocks.{l}.{k}"
            lapis[nm] = round(loss_korpus(lambda si: {nm: lambda t, _: torch.zeros_like(t)}) - dasar, 4)
    print("ablasi nol satu lapis penuh (Δloss):", lapis)
    # kombinasi lintas lapis (paritas untuk ablasi multi-lapis di lab browser)
    kombo = {}
    for nama, daftar, mode in [("rata-rata 0.1+4.2", [(0, 1), (4, 2)], "mean"), ("resample 0.1+4.3", [(0, 1), (4, 3)], "resample"),
                               ("rata-rata 2.6+3.0+4.2", [(2, 6), (3, 0), (4, 2)], "mean")]:
        def buat(si, daftar=daftar, mode=mode):
            fwd = {}
            for l, h in daftar:
                nm = f"blocks.{l}.attn.hook_z"
                f = (hooks.ablate_head(h, "mean", mean=zmean[l][h]) if mode == "mean"
                     else hooks.ablate_head(h, "resample", source=caches[(si + 4) % 8][nm]))
                g = fwd.get(nm)
                fwd[nm] = f if g is None else (lambda t, n, f=f, g=g: f(g(t, n), n))
            return fwd
        kombo[nama] = round(loss_korpus(buat) - dasar, 5)
    print("ABLASI LINTAS LAPIS (Δloss korpus):", kombo)
    x = torch.tensor([tok.encode("Lily was very happy because")])
    she, he = tok.id(" she"), tok.id(" he")
    kombinasi = {}
    for nama, daftar in [("bersih", []), ("nol 4.2", [(4, 2)]), ("nol 4.2+4.0", [(4, 2), (4, 0)]),
                         ("nol 4.2+4.0+4.4", [(4, 2), (4, 0), (4, 4)]), ("nol 8 head lapis 4", [(4, h) for h in range(8)]),
                         ("nol 3.1", [(3, 1)])]:
        lg = hooks.run_with_ablation(M, x, [{"type": "head", "layer": l, "head": h, "mode": "zero"} for l, h in daftar])
        p = torch.softmax(lg[0, -1], -1)
        top3 = [(tok.piece(int(i)), round(float(p[i]), 4)) for i in torch.argsort(p, descending=True)[:3]]
        kombinasi[nama] = dict(LD=round(LD(lg, she, he), 4), p_she=round(float(p[she]), 4), p_he=round(float(p[he]), 4), top3=top3)
        print(f"SHE/HE {nama:<20} LD {kombinasi[nama]['LD']:+.4f} | p(she) {kombinasi[nama]['p_she']:.4f} | "
              f"p(he) {kombinasi[nama]['p_he']:.4f} | top-3 {top3}")
    if a.json:
        json.dump(dict(dasar=dasar, dloss={m: {k: round(v, 5) for k, v in d.items()} for m, d in hasil.items()},
                       lapis=lapis, kombinasi=kombinasi, lintas_lapis=kombo), open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("tersimpan:", a.json)
    print(f"waktu {time.time() - t0:.1f} detik (CPU, satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
