"""induction_cpu.py — skor induction / previous-token / duplicate-token per head + aset gpt2-induction.

Tingkat verifikasi: [dijalankan] inferensi CPU. Modul M41, bagian s-induction-head.
Jalankan dari folder modules/m41-interp-dasar/code/:
    python induction_cpu.py --model 260k                              # stories260K, < 20 detik
    python induction_cpu.py --model gpt2 --json out/gpt2_skor.json    # GPT-2 small: skor + loss per posisi, ±10–30 detik
    python induction_cpu.py --model gpt2 --ablate-layers 0-5          # ablasi rata-rata per head, lapis 0..5 (±1–3 menit)
    python induction_cpu.py --model gpt2 --ablate-layers 6-11         # lapis 6..11 (dipecah agar tiap proses ≤ ±3 menit)
    python induction_cpu.py --asset ../../../assets/models/gpt2-induction.js   # gabungkan out/*.json → aset lab
Protokol (R41 §2.4): BOS + n token acak (mulberry32 seed 1948, rng.int) diulang dua kali, 8 sekuens, n = 50.
260K: ID 259..511, BOS 1. GPT-2: ID 1000..19999, BOS 50256 (eksplisit; tokenizer HF tidak menambah BOS).
Skor induction head h = rata-rata A_h[q, q − n + 1] untuk q = n+1 … 2n (dirata-rata juga atas 8 sekuens).
"""
import argparse
import base64
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from m41_umum import HERE, ROOT, muat
from llm_mini import hooks
from llm_mini.rng import Rng

N, B, SEED = 50, 8, 1948
REPO = "openai-community/gpt2"
POLA_HEAD = ["5.5", "6.9", "7.10", "5.1", "7.2", "4.11", "3.0", "0.3"]   # pola sekuens pertama yang dikemas ke aset


def urut(Mx, k=8):
    o = np.dstack(np.unravel_index(np.argsort(-Mx.ravel()), Mx.shape))[0][:k]
    return [(f"{a}.{b}", round(float(Mx[a, b]), 4)) for a, b in o]


def skor_260k():
    M, tok = muat()
    s = hooks.induction_scores(M, seq_len=N, n_seq=B, seed=SEED, lo=259, hi=511, bos=1)
    ind, prev, dup = (s[k].numpy() for k in ("induction", "prev", "duplicate"))
    print("260K sekuens pertama:", s["seqs"][0][:12], "…")
    print("260K induction teratas:", urut(ind, 6))
    print("260K previous-token teratas:", urut(prev, 4))
    print("260K duplicate teratas:", urut(dup, 3))
    print(f"260K loss ulangan 1 {s['loss_rep1']:.4f} → ulangan 2 {s['loss_rep2']:.4f} nat (ln 512 = {np.log(512):.4f})")
    return dict(induction=np.round(ind, 4).tolist(), prev=np.round(prev, 4).tolist(), duplicate=np.round(dup, 4).tolist(),
                loss_rep1=round(s["loss_rep1"], 4), loss_rep2=round(s["loss_rep2"], 4), seq0=s["seqs"][0])


def gpt2():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokz = AutoTokenizer.from_pretrained(REPO)
    m = AutoModelForCausalLM.from_pretrained(REPO, attn_implementation="eager", dtype=torch.float32).eval()
    r = Rng(SEED)
    seqs = []
    for _ in range(B):
        s = [r.int(1000, 19999) for _ in range(N)]
        seqs.append([tokz.bos_token_id] + s + s)
    return m, tokz, torch.tensor(seqs)


@torch.no_grad()
def skor_gpt2():
    m, tokz, X = gpt2()
    o = m(X, output_attentions=True)                                  # tanpa eager: daftar attention kosong
    A = torch.stack(o.attentions).numpy()                             # (12 lapis, 8, 12 head, 101, 101)
    lp = torch.log_softmax(o.logits[:, :-1].float(), -1)
    nll = -lp.gather(2, X[:, 1:, None])[..., 0].numpy()             # (8, 100): nll[:, i] = loss token i+1
    q, pq = np.arange(N + 1, 2 * N + 1), np.arange(2, 2 * N + 1)
    ind = A[:, :, :, q, q - N + 1].mean(axis=(1, 3))
    dup = A[:, :, :, q, q - N].mean(axis=(1, 3))
    prev = A[:, :, :, pq, pq - 1].mean(axis=(1, 3))
    # varian tutorial TransformerLens: diagonal offset −(n−1) penuh (ikut 2 entri dari ulangan pertama)
    diag = np.array([[np.mean([np.diagonal(A[l, b, h], offset=-(N - 1)).mean() for b in range(B)]) for h in range(12)]
                     for l in range(12)])
    l1, l2 = float(nll[:, 1:N].mean()), float(nll[:, N:2 * N].mean())
    print("GPT-2 induction teratas:", urut(ind))
    print("GPT-2 previous-token teratas:", urut(prev, 4))
    print("GPT-2 duplicate teratas:", urut(dup, 3))
    print("GPT-2 varian diagonal gaya tutorial TL, teratas:", urut(diag, 3))
    print("GPT-2 jumlah head induction > 0,4:", int((ind > 0.4).sum()), "| > 0,2:", int((ind > 0.2).sum()))
    print(f"GPT-2 loss ulangan 1 {l1:.4f} → ulangan 2 {l2:.4f} nat | loss per posisi indeks 50/51/52:",
          [round(float(v), 3) for v in nll.mean(0)[50:53]])
    pola = {}
    for nm in POLA_HEAD:                                              # segitiga bawah, uint8 (p · 255 dibulatkan)
        l, h = map(int, nm.split("."))
        P = A[l, 0, h]
        tri = np.concatenate([P[i, :i + 1] for i in range(P.shape[0])])
        pola[nm] = base64.b64encode(np.clip(np.rint(tri * 255), 0, 255).astype(np.uint8).tobytes()).decode()
    return dict(induction=np.round(ind, 4).tolist(), prev=np.round(prev, 4).tolist(), duplicate=np.round(dup, 4).tolist(),
                induction_tl_diag=np.round(diag, 4).tolist(), loss_rep1=round(l1, 4), loss_rep2=round(l2, 4),
                per_pos_loss=[round(float(v), 3) for v in nll.mean(0)], seq0=X[0].tolist(),
                seq0_tokens=[tokz.decode([t]) for t in X[0].tolist()], pola=pola)


@torch.no_grad()
def ablasi_gpt2(l0, l1):
    """Ablasi rata-rata per head: masukan c_proj (z gabungan) head h diganti rata-rata semua posisi 8 sekuens.
    Efek = loss ulangan kedua sesudah − sebelum. 12 head × (l1 − l0 + 1) lapis forward batch 8 × 101."""
    m, _, X = gpt2()
    blocks, z = m.transformer.h, {}
    hs = [blocks[l].attn.c_proj.register_forward_pre_hook(lambda mod, a, l=l: z.__setitem__(l, a[0].detach().clone()))
          for l in range(12)]
    m(X)
    for h in hs:
        h.remove()
    zmean = {l: z[l].reshape(-1, 768).mean(0) for l in range(12)}

    def rep2(l=None, h=None):
        hd = None
        if l is not None:
            def pre(mod, a):
                x = a[0].clone()
                x[..., h * 64:(h + 1) * 64] = zmean[l][h * 64:(h + 1) * 64]
                return (x,)
            hd = blocks[l].attn.c_proj.register_forward_pre_hook(pre)
        lg = m(X).logits
        if hd:
            hd.remove()
        lp = torch.log_softmax(lg[:, :-1], -1)
        return float((-lp.gather(2, X[:, 1:, None])[..., 0])[:, N:2 * N].mean())

    base = rep2()
    out = {}
    for l in range(l0, l1 + 1):
        t0 = time.time()
        out[l] = [round(rep2(l, h) - base, 4) for h in range(12)]
        print(f"   lapis {l}: Δloss ulangan 2 per head {out[l]} ({time.time() - t0:.1f} dtk)", flush=True)
    return dict(base_rep2=round(base, 4), lapis=out)


def tulis_aset(path):
    sk = json.load(open(HERE / "out" / "gpt2_skor.json", encoding="utf-8"))
    abl, base = [[None] * 12 for _ in range(12)], None
    for f in sorted(glob.glob(str(HERE / "out" / "gpt2_ablasi_*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        base = d["base_rep2"]
        for l, v in d["lapis"].items():
            abl[int(l)] = v
    if any(v is None for row in abl for v in row):
        raise SystemExit("ablasi belum lengkap: jalankan --ablate-layers 0-5 dan 6-11 dulu")
    rev = (Path(ROOT) / ".work/cache/hf/hub/models--openai-community--gpt2/refs/main")
    import transformers
    meta = {"model": REPO, "lisensi": "MIT (model card openai-community/gpt2)",
            "revisi": rev.read_text().strip() if rev.exists() else None, "dibuat": "2026-12-26",
            "skrip": "modules/m41-interp-dasar/code/induction_cpu.py",
            "pustaka": f"torch {torch.__version__}, transformers {transformers.__version__}, float32, attn_implementation='eager', CPU",
            "protokol": "BOS 50256 + 50 token acak ID 1000..19999 (mulberry32 seed 1948, rng.int) diulang 2x; 8 sekuens; "
                        "induction = rata-rata A[q, q-49] untuk q = 51..100; duplicate = A[q, q-50]; prev = A[q, q-1] untuk q = 2..100",
            "ablasi": "rata-rata per head: masukan c_proj head h diganti rata-rata semua posisi 8 sekuens; efek = Δ loss ulangan 2 (nat)",
            "pola": "segitiga bawah A[q, 0..q] sekuens pertama, uint8 = round(p * 255), q = 0..100"}
    aset = dict(format="gpt2-induction-v1", meta=meta, n=N, T=2 * N + 1, induction=sk["induction"], prev=sk["prev"],
                duplicate=sk["duplicate"], induction_tl_diag=sk["induction_tl_diag"], mean_ablation_drep2=abl,
                base_rep2=base, loss_rep1=sk["loss_rep1"], loss_rep2=sk["loss_rep2"], per_pos_loss=sk["per_pos_loss"],
                seq0=sk["seq0"], seq0_tokens=sk["seq0_tokens"], pola=sk["pola"])
    teks = ("/* gpt2-induction — skor induction / previous-token / duplicate-token 144 head GPT-2 small (openai-community/gpt2, MIT),\n"
            "   efek ablasi rata-rata per head, loss per posisi, dan pola attention 8 head pada BOS + 50 token acak yang diulang.\n"
            "   Hasil inferensi CPU float32 (praterhitung), bukan training. Rincian: gpt2-induction.NOTICE.md.\n"
            "   Dibuat oleh modules/m41-interp-dasar/code/induction_cpu.py; dipakai M41 (lab-induction). */\n"
            "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
            "V.assets['gpt2-induction'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    Path(path).write_text(teks, encoding="utf-8")
    print(f"aset ditulis: {path} ({len(teks.encode('utf-8')) / 1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["260k", "gpt2"], default=None)
    ap.add_argument("--ablate-layers", default=None, help="mis. 0-5: ablasi rata-rata per head GPT-2 untuk lapis itu")
    ap.add_argument("--asset", default=None, help="tulis aset gpt2-induction.js dari out/gpt2_skor.json + out/gpt2_ablasi_*.json")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    out = None
    if a.asset:
        tulis_aset(a.asset)
    elif a.model == "gpt2" and a.ablate_layers:
        l0, l1 = map(int, a.ablate_layers.split("-"))
        out = ablasi_gpt2(l0, l1)
        print("GPT-2 loss ulangan 2 tanpa ablasi:", out["base_rep2"])
        a.json = a.json or str(HERE / "out" / f"gpt2_ablasi_{l0:02d}_{l1:02d}.json")
    elif a.model == "gpt2":
        out = skor_gpt2()
        a.json = a.json or str(HERE / "out" / "gpt2_skor.json")
    else:
        out = skor_260k()
    if out is not None and a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), ensure_ascii=False)
        print("tersimpan:", a.json)
    print(f"waktu {time.time() - t0:.1f} detik (CPU, satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
