"""test_hooks.py — uji project/llm_mini/hooks.py (milik M41) pada stories260K.  [dijalankan] CPU, < 10 detik.

Jalankan dari folder modules/m41-interp-dasar/code/:
    python test_hooks.py            (cetak ringkasan)
    python -m pytest test_hooks.py  (mode pytest)
Angka acuan dari research/R41-interp-dasar.md §4.9 dan §7 (forward independen m41lib.py riset).
"""
import math

import torch

from m41_umum import LD, muat
from llm_mini import hooks

M, TOK = muat()
A, B = TOK.id(" she"), TOK.id(" he")
BERSIH = torch.tensor([TOK.encode("Lily was very happy because")])
RUSAK = torch.tensor([TOK.encode("Tim was very happy because")])


def test_tanpa_hook_identik():
    """Hook yang hanya membaca (cache semua 31 titik) tidak mengubah logit sedikit pun."""
    with torch.no_grad():
        dasar, _ = M(BERSIH)
    lg, cache = hooks.run_with_cache(M, BERSIH)
    assert torch.equal(lg, dasar)
    assert len(hooks.hook_points(M)) == 31 and len(cache) == 31
    with torch.no_grad():                                         # sesudah konteks: tidak ada hook tertinggal
        lagi, _ = M(BERSIH)
    assert torch.equal(lagi, dasar)


def test_ablasi_nol_head_4_2():
    """Nol-kan z head 4.2: LD 1,4200 → 0,2418 (R41 §7.3); stub run_with_ablation = pembuat hook ablate_head."""
    lg0 = hooks.run_with_hooks(M, BERSIH, {})
    lg1 = hooks.run_with_ablation(M, BERSIH, [{"type": "head", "layer": 4, "head": 2, "mode": "zero"}])
    lg2 = hooks.run_with_hooks(M, BERSIH, {"blocks.4.attn.hook_z": hooks.ablate_head(2, "zero")})
    assert abs(LD(lg0, A, B) - 1.42001) < 2e-4
    assert abs(LD(lg1, A, B) - 0.2418) < 2e-4
    assert torch.equal(lg1, lg2)


def test_patch_residual_dan_head():
    """Denoising: resid_pre lapis 4 posisi 1 → 0,9607; z head 4.2 posisi akhir → 0,7128 (R41 §4.9)."""
    lc, cc = hooks.run_with_cache(M, BERSIH)
    lr = hooks.run_with_hooks(M, RUSAK, {})
    ldc, ldr = LD(lc, A, B), LD(lr, A, B)
    p1 = hooks.run_with_hooks(M, RUSAK, {"blocks.4.hook_resid_pre": hooks.patch_from(cc, pos=1)})
    p2 = hooks.run_with_patch(M, RUSAK, [{"point": "z", "layer": 4, "pos": -1, "head": 2,
                                          "value": cc["blocks.4.attn.hook_z"][0, -1, 2]}])
    assert abs((LD(p1, A, B) - ldr) / (ldc - ldr) - 0.9607) < 3e-3
    assert abs((LD(p2, A, B) - ldr) / (ldc - ldr) - 0.7128) < 3e-3


def test_pola_attention_dihitung_ulang():
    """Pola dari hook_qkv = pola jalur eksplisit attention (return_attn=True) sampai 1e-5."""
    _, cache = hooks.run_with_cache(M, BERSIH)
    A4 = hooks.attention_pattern(M, cache["blocks.4.attn.hook_qkv"], 4)[0]
    blk = M.transformer.h[4]
    with torch.no_grad():
        x = blk.ln_1(cache["blocks.4.hook_resid_pre"])
        T = x.shape[1]
        _, att = blk.attn(x, rope=(M.rope_cos[:T], M.rope_sin[:T]), return_attn=True)
    assert float((A4 - att[0]).abs().max()) < 1e-5
    assert abs(float(A4[2, -1, 1]) - 0.872) < 2e-3                # head 4.2 dari "because" ke " Lily" (R41 §7.4)


def test_dla_eksak_dan_lens():
    """Jumlah DLA 11 komponen = LD (skala beku); lens lapis akhir = logit model."""
    lg, cache = hooks.run_with_cache(M, BERSIH)
    d = hooks.direct_logit_attribution(M, cache, A, B)
    assert abs(d["total"] - LD(lg, A, B)) < 1e-4
    assert abs(d["attn4"] - 2.3689) < 2e-3 and abs(d["mlp4"] + 1.1434) < 2e-3
    assert abs(d["heads"]["4.2"] - 1.2388) < 2e-3
    lens = hooks.logit_lens(M, cache["blocks.4.hook_resid_post"])
    assert float((lens - lg).abs().max()) < 1e-5


def test_capture_stub():
    """capture() gaya LM JS: bentuk dan isi sama dengan run_with_cache."""
    with hooks.capture(M, ["resid_post", "z", "attn_pattern"], layers=[2, 4]) as acts:
        with torch.no_grad():
            M(BERSIH)
    _, cache = hooks.run_with_cache(M, BERSIH)
    assert tuple(acts["resid_post"][4].shape) == (1, 10, 64)
    assert tuple(acts["z"][2].shape) == (1, 10, 8, 8)
    assert tuple(acts["attn_pattern"][4].shape) == (1, 8, 10, 10)
    assert torch.equal(acts["resid_post"][4], cache["blocks.4.hook_resid_post"])


def test_induction_260k_tidak_ada():
    """Skor induction maksimum stories260K ±0,016 (R41: tidak ada induction head); previous-token 3.6 ±0,739."""
    s = hooks.induction_scores(M, seq_len=50, n_seq=8, seed=1948, lo=259, hi=511)
    assert s["seqs"][0][:6] == [1, 329, 457, 491, 477, 269]
    assert abs(float(s["induction"].max()) - 0.0161) < 2e-3
    assert abs(float(s["prev"][3, 6]) - 0.739) < 2e-3
    assert abs(s["loss_rep1"] - 12.0664) < 1e-2 and abs(s["loss_rep2"] - 11.8467) < 1e-2


if __name__ == "__main__":
    import time
    t0 = time.time()
    uji = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for f in uji:
        f()
        print("LOLOS", f.__name__)
    print(f"{len(uji)} uji lolos dalam {time.time() - t0:.1f} detik (torch {torch.__version__}, {math.floor(torch.get_num_threads())} thread)")
