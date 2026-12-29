"""patching_cpu.py — activation patching pada stories260K: residual × posisi, komponen × posisi, z per head.

Tingkat verifikasi: [dijalankan] inferensi CPU, < 10 detik (opsi --gpt2-ioi: GPT-2 small dari cache HF, ±10–30 detik).
Modul M41, bagian s-patching. Jalankan dari folder modules/m41-interp-dasar/code/:
    python patching_cpu.py --pair A                      # "Lily/Tim was very happy because", a=" she", b=" he"
    python patching_cpu.py --pair B                      # "...named Lily/Tim. One day,", a=" Lily", b=" Tim"
    python patching_cpu.py --pair kustom --clean "One day, Lily saw a big dog. Then" \
        --corrupt "One day, Tim saw a big dog. Then" --a " she" --b " he"
    python patching_cpu.py --pair A --dir noise          # noising: run bersih ditambal dari run rusak
    python patching_cpu.py --gpt2-ioi                    # replikasi kecil IOI: keluaran blok di posisi akhir
Metrik: pemulihan = (LD_tambal − LD_rusak) / (LD_bersih − LD_rusak), LD = logit[a] − logit[b] di posisi akhir.
"""
import argparse
import json
import time

import torch

from m41_umum import LD, muat
from llm_mini import hooks

PASANGAN = {
    "A": ("Lily was very happy because", "Tim was very happy because", " she", " he"),
    "B": ("Once upon a time, there was a little kid named Lily. One day,",
          "Once upon a time, there was a little kid named Tim. One day,", " Lily", " Tim"),
}


def patching_260k(M, tok, clean, corrupt, a, b, arah="denoise"):
    ic, ir = tok.encode(clean), tok.encode(corrupt)
    if len(ic) != len(ir):
        raise SystemExit(f"pasangan harus sama panjang token: {len(ic)} vs {len(ir)} (pilih nama satu token, mis. ' Lily', ' Tim')")
    ta, tb = tok.id(a), tok.id(b)
    xc, xr = torch.tensor([ic]), torch.tensor([ir])
    lc, cc = hooks.run_with_cache(M, xc)
    lr, cr = hooks.run_with_cache(M, xr)
    ldc, ldr = LD(lc, ta, tb), LD(lr, ta, tb)
    if abs(ldc - ldr) < 1e-6:
        raise SystemExit("LD bersih = LD rusak: pasangan tidak berbeda, metrik tidak terdefinisi")
    # denoising: jalankan RUSAK, tambal dari cache BERSIH; noising: kebalikannya
    target, sumber = (xr, cc) if arah == "denoise" else (xc, cr)
    norm = lambda lg: round((LD(lg, ta, tb) - ldr) / (ldc - ldr), 4)                    # noqa: E731
    L, H, T = M.config.n_layer, M.config.n_head, len(ic)
    titik = [f"blocks.{l}.hook_resid_pre" for l in range(L)] + [f"blocks.{L - 1}.hook_resid_post"]
    resid = {nm: [norm(hooks.run_with_hooks(M, target, {nm: hooks.patch_from(sumber, pos=p)})) for p in range(T)]
             for nm in titik}
    komp = {}
    for l in range(L):
        for k in ("hook_attn_out", "hook_mlp_out"):
            nm = f"blocks.{l}.{k}"
            komp[nm] = [norm(hooks.run_with_hooks(M, target, {nm: hooks.patch_from(sumber, pos=p)})) for p in range(T)]
    head_semua, head_akhir = {}, {}
    for l in range(L):
        nm = f"blocks.{l}.attn.hook_z"
        for h in range(H):
            head_semua[f"{l}.{h}"] = norm(hooks.run_with_hooks(M, target, {nm: hooks.patch_from(sumber, head=h)}))
            head_akhir[f"{l}.{h}"] = norm(hooks.run_with_hooks(M, target, {nm: hooks.patch_from(sumber, pos=T - 1, head=h)}))
    A4 = hooks.attention_pattern(M, cc["blocks.4.attn.hook_qkv"], 4)[0]
    pola = {f"4.{h}": [round(float(v), 4) for v in A4[h, -1]] for h in (0, 2, 4)}
    p = lambda lg, t: round(float(torch.softmax(lg[0, -1], -1)[t]), 4)                  # noqa: E731
    return dict(clean=clean, corrupt=corrupt, a=a, b=b, arah=arah, ids_clean=ic, ids_corrupt=ir,
                beda_posisi=[i for i in range(T) if ic[i] != ir[i]], LD_bersih=round(ldc, 5), LD_rusak=round(ldr, 5),
                p_bersih={a: p(lc, ta), b: p(lc, tb)}, p_rusak={a: p(lr, ta), b: p(lr, tb)},
                residual=resid, komponen=komp, head_semua=head_semua, head_akhir=head_akhir, pola_dari_akhir_bersih=pola)


@torch.no_grad()
def gpt2_ioi():
    """Replikasi kecil IOI (Wang dkk. 2022) dengan hook PyTorch pada GPT-2 small HF: tambal keluaran blok l di posisi
    akhir dari run bersih ke run rusak (subjek kedua diganti Mary). Sama dengan demo nnsight R41 §4.8."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokz = AutoTokenizer.from_pretrained("openai-community/gpt2")
    m = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32).eval()
    bersih = "When Mary and John went to the store, John gave a drink to"
    rusak = "When Mary and John went to the store, Mary gave a drink to"
    xb, xr = tokz(bersih, return_tensors="pt").input_ids, tokz(rusak, return_tensors="pt").input_ids
    a, b = tokz(" Mary").input_ids[0], tokz(" John").input_ids[0]
    simpan = {}
    hs = [m.transformer.h[l].register_forward_hook(lambda mod, inp, out, l=l: simpan.__setitem__(l, out.detach().clone()))
          for l in range(12)]
    lb = m(xb).logits
    for h in hs:
        h.remove()
    lr = m(xr).logits
    ldb, ldr = float(lb[0, -1, a] - lb[0, -1, b]), float(lr[0, -1, a] - lr[0, -1, b])
    hasil = {}
    for l in (0, 3, 6, 7, 8, 9, 10, 11):
        def tambal(mod, inp, out, l=l):
            out = out.clone()
            out[0, -1] = simpan[l][0, -1]
            return out
        h = m.transformer.h[l].register_forward_hook(tambal)
        lp = m(xr).logits
        h.remove()
        hasil[l] = round((float(lp[0, -1, a] - lp[0, -1, b]) - ldr) / (ldb - ldr), 4)
    return dict(LD_bersih=round(ldb, 4), LD_rusak=round(ldr, 4), pemulihan_keluaran_blok_posisi_akhir=hasil)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="A", choices=["A", "B", "kustom"])
    ap.add_argument("--clean")
    ap.add_argument("--corrupt")
    ap.add_argument("--a", default=" she")
    ap.add_argument("--b", default=" he")
    ap.add_argument("--dir", default="denoise", choices=["denoise", "noise"])
    ap.add_argument("--gpt2-ioi", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    t0 = time.time()
    if args.gpt2_ioi:
        r = gpt2_ioi()
        print("GPT-2 IOI LD bersih", r["LD_bersih"], "rusak", r["LD_rusak"])
        print("   pemulihan bila keluaran blok l di posisi akhir ditambal:", r["pemulihan_keluaran_blok_posisi_akhir"])
    else:
        M, tok = muat()
        if args.pair == "kustom":
            clean, corrupt, a, b = args.clean, args.corrupt, args.a, args.b
        else:
            clean, corrupt, a, b = PASANGAN[args.pair]
        r = patching_260k(M, tok, clean, corrupt, a, b, args.dir)
        print(f"PASANGAN {args.pair} ({args.dir}): {clean!r} / {corrupt!r}, a={a!r}, b={b!r}")
        print("   LD bersih", r["LD_bersih"], "| LD rusak", r["LD_rusak"], "| beda posisi", r["beda_posisi"],
              "| p bersih", r["p_bersih"], "| p rusak", r["p_rusak"])
        print("   residual × posisi (baris = titik, kolom = posisi):")
        for nm, baris in r["residual"].items():
            print(f"     {nm:<26}", baris)
        print("   komponen di posisi akhir:", {k: v[-1] for k, v in r["komponen"].items()})
        # denoising: nilai besar = head cukup membawa informasi; noising: nilai kecil = head perlu
        urut = (lambda kv: -abs(kv[1])) if args.dir == "denoise" else (lambda kv: kv[1])
        judul = "6 terbesar" if args.dir == "denoise" else "6 terkecil = paling merusak"
        print(f"   z per head, posisi akhir ({judul}):", sorted(r["head_akhir"].items(), key=urut)[:6])
        print(f"   z per head, semua posisi ({judul}):", sorted(r["head_semua"].items(), key=urut)[:6])
        print("   pola dari posisi akhir (bersih), head 4.0/4.2/4.4:",
              {k: [v[0], v[1]] for k, v in r["pola_dari_akhir_bersih"].items()}, "(ke BOS, ke posisi 1)")
    if args.json:
        json.dump(r, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("tersimpan:", args.json)
    print(f"waktu {time.time() - t0:.1f} detik (CPU, satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
