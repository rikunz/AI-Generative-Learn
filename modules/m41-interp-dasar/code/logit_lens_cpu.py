"""logit_lens_cpu.py — logit lens, direct logit attribution (DLA), dan geometri residual stories260K.

Tingkat verifikasi: [dijalankan] inferensi CPU, < 10 detik. Modul M41, bagian s-ruang-residual dan s-logit-lens.
Jalankan dari folder modules/m41-interp-dasar/code/:
    python logit_lens_cpu.py                                   # tiga prompt bawaan + DLA + geometri
    python logit_lens_cpu.py --prompt "Once upon a time" --target ","
    python logit_lens_cpu.py --json out/logit_lens.json        # vektor uji paritas untuk labs.js (selftest)
Semua titik baca lewat project/llm_mini/hooks.py: resid_pre[0] (= embedding) dan resid_post[0..4].
"""
import argparse
import json
import time

import numpy as np
import torch

from m41_umum import KORPUS, LD, muat
from llm_mini import hooks

BAWAAN = [("Lily was very happy because", " she"),
          ("Once upon a time, there was a little kid named Lily. One day,", " Lily"),
          ("Once upon a time", ",")]
TITIK = ["embed", "b0", "b1", "b2", "b3", "b4"]


def titik_baca(cache, L):
    """6 titik: resid_pre[0] (embedding) lalu resid_post[0..L-1]; → tensor (L+1, T, d)."""
    xs = [cache["blocks.0.hook_resid_pre"][0]] + [cache[f"blocks.{l}.hook_resid_post"][0] for l in range(L)]
    return torch.stack(xs)


def lens_tabel(M, tok, prompt, target):
    ids = tok.encode(prompt)
    logits, cache = hooks.run_with_cache(M, torch.tensor([ids]))
    L = M.config.n_layer
    R = titik_baca(cache, L)
    lg = hooks.logit_lens(M, R)                                   # (L+1, T, V)
    P = torch.softmax(lg, -1)
    tgt = tok.id(target)
    # warna "p token benar": token berikutnya yang sebenarnya; di posisi akhir = prediksi teratas model
    benar = ids[1:] + [int(logits[0, -1].argmax())]
    top1 = [[tok.piece(int(P[i, t].argmax())) for t in range(len(ids))] for i in range(L + 1)]
    warna = [[round(float(P[i, t, benar[t]]), 4) for t in range(len(ids))] for i in range(L + 1)]
    p_last = [round(float(P[i, -1, tgt]), 4) for i in range(L + 1)]
    rank = [int((lg[i, -1] > lg[i, -1, tgt]).sum()) + 1 for i in range(L + 1)]
    beda_akhir = float((lg[-1] - logits[0]).abs().max())
    return dict(prompt=prompt, ids=ids, target=target, top1=top1, warna=warna, p_target_akhir=p_last,
                peringkat=rank, lens_akhir_vs_logit=beda_akhir)


def dla(M, tok, prompt, a, b):
    ids = tok.encode(prompt)
    logits, cache = hooks.run_with_cache(M, torch.tensor([ids]))
    d = hooks.direct_logit_attribution(M, cache, tok.id(a), tok.id(b))
    komp = {k: round(v, 4) for k, v in d.items() if k not in ("heads", "scale", "total")}
    top = sorted(d["heads"].items(), key=lambda kv: -abs(kv[1]))[:6]
    return dict(prompt=prompt, a=a, b=b, komponen=komp, jumlah=round(d["total"], 5),
                LD_asli=round(LD(logits, tok.id(a), tok.id(b)), 5), skala=round(d["scale"], 4),
                head_teratas=[(k, round(v, 4)) for k, v in top])


@torch.no_grad()
def geometri(M, tok, prompt):
    """Residual 6 titik dibagi RMS-nya, PCA 3 komponen, aturan tanda: loading |terbesar| tiap PC positif."""
    ids = tok.encode(prompt)
    logits, cache = hooks.run_with_cache(M, torch.tensor([ids]))
    L = M.config.n_layer
    R = titik_baca(cache, L)                                      # (6, T, 64)
    norma = R.norm(dim=-1).mean(1)                                # norma rata-rata per titik
    Rn = R / torch.sqrt((R * R).mean(-1, keepdim=True) + 1e-5)
    X = Rn.reshape(-1, R.shape[-1]).double().numpy()
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    evr = S ** 2 / (S ** 2).sum()
    P3 = (X - mu) @ Vt[:3].T
    for k in range(3):
        if Vt[k, np.argmax(np.abs(Vt[k]))] < 0:
            Vt[k] *= -1
            P3[:, k] *= -1
    P3 = P3.reshape(L + 1, len(ids), 3)
    g = M.transformer.ln_f.weight
    she = M.lm_head.weight[tok.id(" she")]
    cos = [round(float(torch.nn.functional.cosine_similarity(g * Rn[i, -1], she, dim=0)), 4) for i in range(L + 1)]
    return dict(prompt=prompt, norma=[round(float(v), 3) for v in norma], evr3=[round(float(v), 4) for v in evr[:3]],
                koord_akhir=[[round(float(x), 4) for x in P3[i, -1]] for i in range(L + 1)], cos_she_akhir=cos)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--target", default=None, help="token target untuk p dan peringkat di posisi akhir")
    ap.add_argument("--json", default=None, help="simpan vektor uji ke berkas JSON")
    a = ap.parse_args()
    t0 = time.time()
    M, tok = muat()
    daftar = [(a.prompt, a.target or ",")] if a.prompt else BAWAAN
    out = {"lens": [], "dla": [], "geometri": None}
    for prompt, target in daftar:
        r = lens_tabel(M, tok, prompt, target)
        out["lens"].append(r)
        print(f"LENS {prompt!r} target {target!r}")
        print("   p target di posisi akhir per titik", dict(zip(TITIK, r["p_target_akhir"])))
        print("   peringkat target", r["peringkat"], "| lens b4 vs logit model, selisih maks", r["lens_akhir_vs_logit"])
        for nama, baris in zip(TITIK, r["top1"]):
            print(f"   {nama:>5} top-1:", [s.replace(" ", "␣") for s in baris])
    # jebakan layer awal: lens di titik embedding menebak token masukan itu sendiri?
    sama = total = 0
    for cerita in KORPUS:
        ids = tok.encode(cerita)
        _, cache = hooks.run_with_cache(M, torch.tensor([ids]), names=["blocks.0.hook_resid_pre"])
        tebak = hooks.logit_lens(M, cache["blocks.0.hook_resid_pre"][0]).argmax(-1)
        sama += int((tebak == torch.tensor(ids)).sum())
        total += len(ids)
    out["embed_cermin_input"] = [sama, total]
    print(f"EMBED lens top-1 == token masukan pada korpus uji: {sama} / {total}")
    if not a.prompt:
        for prompt, x, y in [("Lily was very happy because", " she", " he"), ("Tim was very happy because", " she", " he"),
                             ("Once upon a time, there was a little kid named Lily. One day,", " Lily", " Tim")]:
            d = dla(M, tok, prompt, x, y)
            out["dla"].append(d)
            print(f"DLA {prompt!r} ({x!r} − {y!r}) skala beku s = {d['skala']}")
            print("   ", d["komponen"])
            print("    jumlah", d["jumlah"], "= LD asli", d["LD_asli"], "| head teratas", d["head_teratas"])
        g = geometri(M, tok, "Lily was very happy because")
        out["geometri"] = g
        print("GEOMETRI norma rata-rata per titik", g["norma"], "| EVR 3 PC", g["evr3"])
        print("   koordinat PCA token terakhir per titik", g["koord_akhir"])
        print("   kosinus g⊙x̂ (posisi akhir) ke W_E[' she']", g["cos_she_akhir"])
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("tersimpan:", a.json)
    print(f"waktu {time.time() - t0:.1f} detik (CPU, satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
