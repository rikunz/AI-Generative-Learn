r"""Residual stream stories260K: norma per lapis, kontribusi langsung ke logit (DLA), ablasi, logit lens.

Modul M12 · bagian s-sepanjang-kedalaman · angka yang sama dengan lab-residual-stream.
Tingkat verifikasi: [dijalankan] (inferensi CPU model publik 260 ribu parameter; tanpa training).

DLA dengan RMSNorm akhir: skala s = sqrt(mean(x_L²) + eps) dihitung dari stream LENGKAP lalu dibekukan, sehingga
logit_t = Σ_c (g_final ⊙ c / s) · E[t] untuk c ∈ {embedding, attn_0, mlp_0, …, attn_4, mlp_4} (11 suku), persis.

Pemakaian (dari folder modul):
  python code/residual_stream_stories.py --prompt "Once upon a time"
  python code/residual_stream_stories.py --korpus 120      # tabel rata-rata atas 120 cerita korpus260k (±40 dtk)
  --sumber hf : unduh bobot dari karpathy/tinyllamas lewat hf_hub_download (bawaan: aset kursus, tanpa jaringan)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stories260k import Model260K, muat  # noqa: E402

torch.set_num_threads(4)
NAMA = ["emb"] + [f"{k}{l}" for l in range(5) for k in ("attn", "mlp")]


def komponen(cap):
    """Daftar 11 tensor (n, d): embedding lalu keluaran attention dan FFN tiap lapis, urut kedalaman."""
    out = [cap["embed"]]
    for l in range(len(cap["attn_out"])):
        out += [cap["attn_out"][l], cap["mlp_out"][l]]
    return out


def analisis_prompt(m, tok, prompt):
    ids = tok.encode(prompt)
    logits, cap = m.run(ids)
    p = F.softmax(logits[-1], -1)
    top = torch.topk(p, 5)
    t = int(top.indices[0])
    print(f"prompt {prompt!r} → ids {ids}")
    print("top-5:", ", ".join(f"{tok.piece(int(i))!r} {float(q):.4f} (logit {float(logits[-1, i]):.4f})" for q, i in zip(top.values, top.indices)))
    g, E, inv = m.T["rms_final"], m.T["cls"], cap["final_scale"][-1]
    dla = [float(((g * c[-1] * inv) * E[t]).sum()) for c in komponen(cap)]
    print(f"DLA ke {tok.piece(t)!r}: " + " · ".join(f"{n} {v:.3f}" for n, v in zip(NAMA, dla)))
    print(f"  jumlah 11 suku {sum(dla):.4f} vs logit {float(logits[-1, t]):.4f} (selisih {abs(sum(dla) - float(logits[-1, t])):.1e})")
    print("ablasi (nolkan satu sublayer) → P(target):", " · ".join(
        f"{n} {float(F.softmax(m.run(ids, ablate={(n[:-1], int(n[-1]))})[0][-1], -1)[t]):.4f}" for n in NAMA[1:]))
    a0 = m.run(ids, ablate={("mlp", 0)})[0][-1]
    print(f"  tanpa mlp0: top-1 {tok.piece(int(a0.argmax()))!r} p {float(F.softmax(a0, -1).max()):.4f}")
    norms = [float(cap["embed"][-1].norm())] + [float(r[-1].norm()) for r in cap["resid_post"]]
    print("norma stream posisi terakhir:", " → ".join(f"{v:.3f}" for v in norms))
    lens = [cap["embed"][-1]] + [r[-1] for r in cap["resid_post"]]
    print("logit lens P(target):", " · ".join(f"{float(F.softmax(m.lens(x), -1)[t]):.4f}" for x in lens),
          "| top-1:", [tok.piece(int(m.lens(x).argmax())) for x in lens])


def analisis_korpus(m, cfg, W, tok, n):
    from statistik_neuron_ffn import bangkitkan                         # resep korpus R01 §4.4 (hash dicek di sana)
    t0 = time.time()
    _, K = bangkitkan(cfg, W, tok)
    K = K[:n]
    posisi, norm_r = 0, torch.zeros(6)
    norm_c, dla = torch.zeros(11), torch.zeros(11)
    nll = {k: 0.0 for k in ["base"] + NAMA[1:]}
    for s in K:
        ids = torch.tensor(s)
        logits, cap = m.run(s)
        tgt = ids[2:]                                                  # posisi 1..n-2 (lewati BOS) memprediksi token berikutnya
        sl = slice(1, len(s) - 1)
        posisi += len(tgt)
        nll["base"] += float(F.cross_entropy(logits[sl], tgt, reduction="sum"))
        res = [cap["embed"]] + cap["resid_post"]
        norm_r += torch.stack([r[sl].norm(dim=-1).sum() for r in res])
        g, E, inv = m.T["rms_final"], m.T["cls"], cap["final_scale"][sl]
        for i, c in enumerate(komponen(cap)):
            norm_c[i] += c[sl].norm(dim=-1).sum()
            dla[i] += ((g * c[sl] * inv) * E[tgt]).sum()
        for nm in NAMA[1:]:
            lg = m.run(s, ablate={(nm[:-1], int(nm[-1]))})[0]
            nll[nm] += float(F.cross_entropy(lg[sl], tgt, reduction="sum"))
    print(f"korpus: {len(K)} cerita, {posisi:,} posisi (BOS dikecualikan) · {time.time() - t0:.1f} s")
    print("norma stream rata-rata (emb, post0..post4):", [round(float(v), 3) for v in norm_r / posisi])
    print("norma keluaran rata-rata:", " · ".join(f"{nm} {float(v):.2f}" for nm, v in zip(NAMA, norm_c / posisi)))
    print("DLA rata-rata ke token benar:", " · ".join(f"{nm} {float(v):.3f}" for nm, v in zip(NAMA, dla / posisi)))
    tot = float(dla.sum() / posisi)
    ffn, att = float(dla[2::2].sum() / posisi), float(dla[1::2].sum() / posisi)
    print(f"  total {tot:.2f}: FFN {ffn:.2f} ({ffn / tot:.0%}) · attention {att:.2f} ({att / tot:.0%}) · embedding {float(dla[0] / posisi):.2f}")
    print(f"loss dasar {nll['base'] / posisi:.4f}; bila dinolkan:", " · ".join(f"{nm} {nll[nm] / posisi:.4f}" for nm in NAMA[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--korpus", type=int, default=0, help="jumlah cerita korpus untuk tabel rata-rata (0 = lewati)")
    ap.add_argument("--sumber", choices=["aset", "hf"], default="aset")
    a = ap.parse_args()
    t0 = time.time()
    cfg, W, tok = muat(a.sumber)
    m = Model260K(cfg, W)
    print(f"stories260K: d {cfg['dim']}, L {cfg['L']}, H {cfg['H']}/{cfg['KV']} KV, d_ff {cfg['hidden']}, V {cfg['V']}, tied {cfg['shared']}")
    analisis_prompt(m, tok, a.prompt)
    if a.korpus:
        analisis_korpus(m, cfg, W, tok, a.korpus)
    print(f"selesai {time.time() - t0:.1f} s (satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
