"""buat_aset.py — kemas keluaran vlm_cpu.py + kontrastif_cpu.py menjadi assets/models/vlm-artefak.js. [dijalankan]

Masukan : <folder_keluaran>/vlm_ekstraksi.json, vlm_jawaban.json, clip_artefak.json, gambar/*.png (gambar_lab.folder_keluaran)
Keluaran: assets/models/vlm-artefak.js (mengisi VAI.assets['vlm-artefak'])
Pemadatan: attention uint8 dengan skala per baris (q, layer, head); massa attention dan peluang logit lens uint16 (x 65535);
vektor CLIP float32. Setelah dikemas, angka uji riset dihitung ulang dari data terkompresi (harus sama).

Pemakaian (dari folder modul): python code/buat_aset.py
"""
import base64
import json
import os

import sys

import numpy as np

AKAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AKAR)
from gambar_lab import folder_keluaran  # noqa: E402
KEL = folder_keluaran()
TUJUAN = os.path.normpath(os.path.join(AKAR, "..", "..", "..", "assets", "models", "vlm-artefak.js"))
TANGGAL = "2026-12-26"


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def main():
    vx = json.load(open(os.path.join(KEL, "vlm_ekstraksi.json"), encoding="utf-8"))
    vj = json.load(open(os.path.join(KEL, "vlm_jawaban.json"), encoding="utf-8"))
    cl = json.load(open(os.path.join(KEL, "clip_artefak.json"), encoding="utf-8"))
    gambar = {}
    for n in cl["images"]:
        with open(os.path.join(KEL, "gambar", n + ".png"), "rb") as f:
            gambar[n] = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

    A = np.array(vx["atensi"], dtype=np.float64)                 # (30, 9, 13, 64)
    A = A.transpose(2, 0, 1, 3)                                  # -> (13 query, 30 layer, 9 head, 64 sel)
    skala = A.max(-1)                                            # (13, 30, 9)
    q8 = np.round(A / np.maximum(skala[..., None], 1e-12) * 255).astype(np.uint8)
    massa = np.array(vx["massa_gambar"]).transpose(2, 0, 1)      # (13, 30, 9)
    pertama = np.array(vx["massa_token_pertama"]).transpose(2, 0, 1)
    sas = np.array(vx["logit_lens_sasaran"])                     # (31, 64, 9)

    # ---- cek: angka uji riset dari data terkompresi
    A2 = q8.astype(np.float64) / 255 * skala[..., None]
    Q = vx["query"]
    tok = vx["token"]
    hasil_uji = {}
    for kata in ("Ġhouse", "Ġsun"):
        p = Q.index(tok.index(kata, Q[0]))
        for lab, k in (("prediktor", p - 1), ("kata", p)):
            peta = A2[k].mean(1).mean(0)
            hasil_uji[f"{kata[1:]}_{lab}"] = {"massa": round(float(massa[k].mean()), 4), "puncak": int(peta.argmax()), "top3": np.argsort(-peta)[:3].tolist()}
    print("uji dari data terkompresi:", json.dumps(hasil_uji))
    print("galat kuantisasi attention maks:", float(np.abs(A2 - A).max()), "| relatif terhadap maks baris:", float((np.abs(A2 - A) / np.maximum(skala[..., None], 1e-12)).max()))

    smol = {
        "model": vx["model"], "revisi": vx["revisi"], "lisensi": vx["lisensi"],
        "tanya": vx["prompt_tanya"], "jawaban_tetap": vx["jawaban_tetap"], "token": tok,
        "posisi_gambar": vx["posisi_gambar"], "posisi_teks": vx["posisi_teks"], "query": Q,
        "jawaban": vj, "norma_gambar": vx["norma_gambar"], "norma_vocab": vx["norma_vocab"],
        "kata": vx["kata"], "norma_kata": vx["norma_kata"], "statistik": vx["statistik"],
        "cos_vocab_top5": vx["cos_vocab_top5"], "cos_kata_top5": vx["cos_kata_top5"],
        "per_layer": vx["per_layer"], "pca": vx["pca"],
        "lens": vx["logit_lens"], "lens_p": vx["logit_lens_p"], "sasaran": vx["sasaran"],
        "lens_sasaran": {"shape": list(sas.shape), "u16": b64(np.round(np.clip(sas, 0, 1) * 65535).astype("<u2"))},
        "atensi": {"shape": list(q8.shape), "u8": b64(q8), "skala": b64(skala.astype("<f4"))},
        "massa_gambar": b64(np.round(massa * 65535).astype("<u2")), "massa_pertama": b64(np.round(pertama * 65535).astype("<u2")),
        "wilayah": vx["wilayah"], "komposisi": vx["komposisi_sel"], "hs30_pasca_norm": vx["hs30_pasca_norm"],
    }
    clip = {
        "model": cl["model"], "sha": cl["sha"], "lisensi": cl["lisensi"], "images": cl["images"], "labels": cl["labels"],
        "kelompok": cl["kelompok"], "dim": len(cl["img"][0]), "logit_scale": round(cl["logit_scale"], 4),
        "img": b64(np.array(cl["img"], dtype="<f4")), "txt": b64(np.array(cl["txt"], dtype="<f4")), "uji_loss": cl["uji_loss"],
    }
    aset = {
        "format": "vlm-artefak-v1",
        "meta": {
            "tanggal": TANGGAL, "dibuat": "modules/m34-vision-language/code/{vlm_cpu,kontrastif_cpu,buat_aset}.py",
            "sumber": "inferensi CPU HuggingFaceTB/SmolVLM-256M-Instruct (Apache-2.0, rev d039ab0d) dan laion/CLIP-ViT-B-32-laion2B-s34B-b79K (MIT, sha 1a25a446) pada 7 gambar sintetis buatan sendiri",
            "lib": "torch 2.16.0+cpu, transformers 5.27.1, Pillow 13.0.0",
        },
        "gambar": gambar, "smol": smol, "clip": clip,
    }
    teks = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
    js = ("/* vlm-artefak — artefak inferensi CPU dua model publik kecil untuk lab M34 (token gambar, hidden state, logit lens,\n"
          "   attention, jawaban greedy SmolVLM-256M; vektor CLIP LAION ViT-B/32) + 7 gambar sintetis buatan sendiri.\n"
          f"   Dibuat builder M34, {TANGGAL}, dengan code/buat_aset.py. Rincian sumber dan lisensi: vlm-artefak.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          f"V.assets['vlm-artefak'] = {teks};\n}})();\n")
    with open(TUJUAN, "w", encoding="utf-8") as f:
        f.write(js)
    print(f"tersimpan {TUJUAN} | {len(js.encode('utf-8')) / 1024:.1f} KB")
    for k, v in (("gambar", gambar), ("smol", smol), ("clip", clip)):
        print(f"  {k}: {len(json.dumps(v, ensure_ascii=False)) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
