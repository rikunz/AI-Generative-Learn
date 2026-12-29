r"""Kemas hasil delta_bobot.py + delta_fungsional.py menjadi aset lab assets/models/delta-finetune.js.

Modul M23 · aset milik M23 (FOUNDATION-SPEC §5, OWNERSHIP.md). Tingkat verifikasi: [dijalankan] (hanya mengemas JSON).
Halaman dibuka lewat file://, jadi aset berupa skrip klasik yang mengisi VAI.assets['delta-finetune'] (tanpa fetch).

Urutan (dari folder modules/m23-peft-lora/code/):
  python delta_bobot.py          # → out/delta.json       (±20 detik, numpy)
  python delta_fungsional.py     # → out/fungsional.json  (±1–2 menit, inferensi torch CPU)
  python buat_aset_delta.py      # → ../../../assets/models/delta-finetune.js
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HEAD = """/* delta-finetune — spektrum nilai singular ΔW = W(SmolLM2-135M-Instruct) − W(SmolLM2-135M), 35 matriks proyeksi
   (lapis 0, 7, 15, 22, 29 × q, k, v, o, gate, up, down) + uji fungsional rank-r. Kedua model Apache-2.0.
   Dibuat oleh modules/m23-peft-lora/code/buat_aset_delta.py; rincian sumber, revisi, dan perubahan: delta-finetune.NOTICE.md.
   Hanya aritmetika bobot dan inferensi CPU; tidak ada training. */
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--delta", default="out/delta.json")
    ap.add_argument("--fungsional", default="out/fungsional.json")
    ap.add_argument("--out", default="../../../assets/models/delta-finetune.js")
    ap.add_argument("--tanggal", default="2026-12-25")
    a = ap.parse_args()
    d = json.load(open(a.delta, encoding="utf-8"))
    f = json.load(open(a.fungsional, encoding="utf-8"))
    rows = []
    for r in d["ringkasan"]:
        rows.append(dict(n=r["nama"], shape=r["shape"], rel=r["rel_change"], tetap=r["persen_tak_berubah"],
                         stable=r["stable_rank"], eff=r["eff_rank"], r50=r["delta_r50"], r90=r["delta_r90"], r99=r["delta_r99"],
                         err=r["delta_err"], W_r90=r["W_r90"], rand_r90=r["rand_r90"], rand_err=r["rand_err"]))
    spek = {k: dict(d=v["sigma_delta"], w=v["sigma_W"], g=v["sigma_rand"]) for k, v in d["spektrum"].items()}
    aset = dict(
        _sumber=d["_sumber"], _fungsional=f["_sumber"], _tanggal=a.tanggal, lisensi="Apache-2.0 (kedua model sumber)",
        base="HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        ft="HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac",
        catatan=("err[r] = galat Frobenius relatif aproksimasi rank-r terbaik = sqrt(1 - energi kumulatif); "
                 "'w' = spektrum W_base; 'g' = matriks Gaussian acak berbentuk dan bernorma sama (numpy seed 23); "
                 "σ dibulatkan 4 angka penting."),
        ringkasan=rows, spektrum=spek, unggulan=d["unggulan"], fungsional=f["hasil"])
    js = HEAD + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\nV.assets['delta-finetune'] = " + \
        json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(js)
    print(f"tulis {os.path.normpath(a.out)} · {len(js.encode('utf-8')) / 1024:.1f} kB · {len(rows)} matriks · {len(f['hasil'])} baris fungsional")
    return 0


if __name__ == "__main__":
    sys.exit(main())
