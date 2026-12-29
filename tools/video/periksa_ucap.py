"""Cari kalimat yang rawan salah ucap sebelum suaranya dibuat. Hanya membaca naskah.

  python periksa_ucap.py [video ...]      tanpa nama: semua video yang belum terpasang

Melaporkan: kalimat yang dimulai singkatan atau istilah asing, kata berakhiran s sebelum kata berawalan s tanpa koma, angka atau simbol yang
belum ditulis dengan huruf, singkatan tanpa lafal, dan kalimat yang terlalu panjang. Aturannya di _swarm/VIDEO-DETAIL-GUIDE.md §4.
"""
import re
import sys

import suara as S

ASING = set("""adam aliasing attention backprop batch blend blur bias bit byte cache caption checkpointing classifier compile conv cross dataset decoder denoiser
detektor diffusion encoder epoch euler feature filter flow frame gradient guidance hash head heun hessian kernel key label latent layer learning linear logit loss mask
max merge momentum muon nearest noise optimizer padding patch piksel pooling pretrained prompt quality query rank raster recall relu residual reward robust sampler sampling
score seed sigmoid skip softmax splat step stride temperature tensor test token tokenizer train training transformer upsample value vektor watermark warmup weight zero""".split()) - {"detektor", "filter", "piksel", "vektor", "label", "bias", "token", "noise"}
L = S.NASKAH["lafal"]
n = 0
for v in sys.argv[1:] or [v for v in S.NASKAH["video"] if not (S.AKAR / f"videos/{v}.mp4").exists()]:
    lafal = {**L, **S.NASKAH["video"][v].get("lafal", {})}
    for i, p in enumerate(S.kalimat(v)):
        t, masalah = p["teks"], []
        for awal in re.findall(r"(?:^|[.!?:]\s+)([\w-]+)", t):
            if awal.lower() in ASING or re.match(r"[A-Z]{2,}|[A-Z][a-z]+[A-Z0-9]", awal):
                masalah.append(f"dimulai '{awal}'")
        masalah += [f"s–s: '{a} {b}'" for a, b in re.findall(r"\b(\w+s) (s\w+)", t)]
        masalah += [f"angka/simbol: '{x}'" for x in re.findall(r"[\d×÷=<>%²√°/]+", t)]
        masalah += [f"tanpa lafal: '{x}'" for x in re.findall(r"\b(?:[A-Z]{2,}[a-z]?|[A-Z]+\d+|\w*[a-z][A-Z]\w*)\b", t) if x not in lafal and not any(x in k for k in lafal)]
        if len(t) > 125:
            masalah.append(f"{len(t)} huruf")
        if masalah:
            n += 1
            print(f"{v} {i}: {'; '.join(masalah)}\n    {t}")
print(f"{n} kalimat perlu dilihat")
