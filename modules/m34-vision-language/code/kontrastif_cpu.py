"""kontrastif_cpu.py — matriks kemiripan gambar–teks CLIP + vektor uji loss kontrastif (softmax dan sigmoid). [dijalankan]

Model : laion/CLIP-ViT-B-32-laion2B-s34B-b79K (MIT), sha 1a25a446712ba5ee05982a381eed697ef9b435cf, ±605 MB sekali unduh.
Mesin : CPU, torch.set_num_threads(4); riset mencatat ±6,5 detik di luar waktu muat.
Keluaran: <folder_keluaran>/clip_artefak.json (lihat gambar_lab.folder_keluaran; dibaca buat_aset.py).

Pemakaian (dari folder modul; HF_HUB_OFFLINE=1 bila model sudah ada di cache):
  python code/kontrastif_cpu.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, CLIPModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gambar_lab import NAMA, buat_gambar, folder_keluaran  # noqa: E402

torch.set_num_threads(4)
MID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
SHA = "1a25a446712ba5ee05982a381eed697ef9b435cf"
OUT = folder_keluaran()

INGGRIS = ["a red circle", "a blue square", "a green triangle", "a house and the sun", "seven blue dots", "the text HALO 2026", "a bar chart"]
INDONESIA = ["lingkaran merah", "kotak biru", "segitiga hijau", "rumah dan matahari", "tujuh titik biru", "tulisan HALO 2026", "diagram batang"]
PENGECOH = ["a cat", "a car", "seekor kucing", "sebuah mobil"]
# tambahan builder (bank label riset tetap di 18 label pertama, urutannya tidak berubah)
WARNA_EN, WARNA_ID = ["red", "blue", "green", "orange"], ["merah", "biru", "hijau", "oranye"]
BENTUK = ["a circle", "a square", "a triangle"]
LABEL = INGGRIS + INDONESIA + PENGECOH + WARNA_EN + WARNA_ID + BENTUK


def clip_loss(S, scale):
    """Loss CLIP: rata-rata cross-entropy per baris (gambar -> teks) dan per kolom (teks -> gambar)."""
    L, y = S * scale, torch.arange(S.shape[0])
    li, lt = F.cross_entropy(L, y), F.cross_entropy(L.T, y)
    return li.item(), lt.item(), ((li + lt) / 2).item()


def siglip_loss(S, t, b):
    """Loss SigLIP (Algoritma 1): label +1 di diagonal, -1 di luar diagonal; jumlah log-sigmoid / n."""
    z = 2 * torch.eye(S.shape[0], dtype=S.dtype) - 1
    return (-F.logsigmoid(z * (S * t + b)).sum() / S.shape[0]).item()


def zero_shot(S, kolom, skala=100.0):
    lg = skala * S[:, kolom]
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p.argmax(1), p


def main():
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MID, revision=SHA)
    clip = CLIPModel.from_pretrained(MID, revision=SHA, dtype=torch.float32).eval()
    t_muat = time.time() - t0
    gambar = buat_gambar()
    ims = [gambar[n] for n in NAMA]
    t1 = time.time()
    with torch.no_grad():
        xi = proc(images=ims, return_tensors="pt")
        xt = proc(text=LABEL, return_tensors="pt", padding=True)
        fi = clip.get_image_features(**xi)
        ft = clip.get_text_features(**xt)
    fi = fi if torch.is_tensor(fi) else fi.pooler_output
    ft = ft if torch.is_tensor(ft) else ft.pooler_output
    fi = fi / fi.norm(dim=-1, keepdim=True)
    ft = ft / ft.norm(dim=-1, keepdim=True)
    S = (fi @ ft.T).numpy().astype(np.float64)
    t_hitung = time.time() - t1
    skala = float(clip.logit_scale.exp())
    print(f"processor {type(proc).__name__} / {type(proc.image_processor).__name__} | pixel_values {tuple(xi['pixel_values'].shape)} | fitur {tuple(fi.shape)} {tuple(ft.shape)}")
    print(f"logit_scale.exp() = {skala:.4f} | patch {clip.config.vision_config.patch_size}, image_size {clip.config.vision_config.image_size}")
    print("diagonal cosine label Inggris:", " ".join(f"{S[i, i]:.3f}" for i in range(7)))
    hasil = {}
    for nama, kol in [("Inggris", list(range(7))), ("Indonesia", list(range(7, 14))), ("Campur + pengecoh (18)", list(range(18)))]:
        am, p = zero_shot(S, kol, 100.0)
        benar = [kol[a] % 7 == i and kol[a] < 14 for i, a in enumerate(am)]
        print(f"zero-shot {nama}: {sum(benar)}/7 benar | argmax: {[LABEL[kol[a]] for a in am]}")
        if nama != "Campur + pengecoh (18)":
            print("   p(benar):", [round(float(p[i, i]), 3) for i in range(7)])
        hasil[nama] = {"benar": int(sum(benar)), "argmax": [LABEL[kol[a]] for a in am]}
    for nama, kol in [("warna Inggris", list(range(18, 22))), ("warna Indonesia", list(range(22, 26))), ("bentuk", list(range(26, 29)))]:
        am, p = zero_shot(S, kol, 100.0)
        print(f"zero-shot {nama}: {[LABEL[kol[a]] for a in am]} | p maks {[round(float(p[i].max()), 3) for i in range(7)]}")
    print("contoh sel: S(teks_halo, 'the text HALO 2026') = %.3f; S(teks_halo, 'tulisan HALO 2026') = %.3f; S(lingkaran_merah, 'a cat') = %.3f"
          % (S[5, 5], S[5, 12], S[0, 14]))

    # ---------------- vektor uji loss (float64) ----------------
    R28 = torch.tensor([[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.0, 0.5, 0.7]], dtype=torch.float64)
    C3 = torch.tensor(np.round(S[:3, :3], 4), dtype=torch.float64)       # 3 x 3 cosine nyata, 4 desimal
    uji = {}
    for nama, M in [("R28_mainan", R28), ("clip_nyata_3", C3)]:
        r = {"S": M.tolist()}
        for sc in (1.0, 10.0, 100.0):
            li, lt, l = clip_loss(M, sc)
            r[f"softmax_s{int(sc)}"] = [round(li, 6), round(lt, 6), round(l, 6)]
        for (t, b) in [(1.0, 0.0), (10.0, -10.0), (10.0, -5.0)]:
            r[f"sigmoid_t{int(t)}_b{int(b)}"] = round(siglip_loss(M, t, b), 6)
        uji[nama] = r
        print(nama, json.dumps(r))
    os.makedirs(OUT, exist_ok=True)
    keluar = {
        "model": MID, "sha": SHA, "lisensi": "MIT", "images": NAMA, "labels": LABEL,
        "kelompok": {"inggris": [0, 7], "indonesia": [7, 14], "pengecoh": [14, 18], "warna_en": [18, 22], "warna_id": [22, 26], "bentuk": [26, 29]},
        "img": fi.numpy().astype(np.float32).tolist(), "txt": ft.numpy().astype(np.float32).tolist(),
        "logit_scale": skala, "zero_shot": hasil, "uji_loss": uji,
    }
    with open(os.path.join(OUT, "clip_artefak.json"), "w", encoding="utf-8") as f:
        json.dump(keluar, f, ensure_ascii=False)
    print(f"waktu: muat {t_muat:.1f} s, hitung {t_hitung:.1f} s | tersimpan {OUT}/clip_artefak.json")


if __name__ == "__main__":
    main()
