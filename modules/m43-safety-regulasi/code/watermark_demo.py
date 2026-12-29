r"""watermark_demo.py — watermark teks "daftar hijau" (Kirchenbauer dkk. 2023) pada model publik kecil, di CPU.

[dijalankan] Python 3.12 + transformers 5.27.1 + torch 2.16.0+cpu. Model: HuggingFaceTB/SmolLM2-135M
(Apache-2.0, commit 93efa2f, dibaca dari cache .work/cache/hf; tidak ada unduhan baru). Waktu ±10–40 detik
(satu mesin, beban paralel), memori < 1 GB. Bukan training: hanya inferensi (generate) dan deteksi.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/watermark_demo.py

Yang diperlihatkan (kotak "Watermark teks" di bagian Regulasi M43):
  1. teks 200 token dengan watermark  → skor z jauh di atas ambang 3,0;
  2. teks 200 token tanpa watermark   → skor z di sekitar 0;
  3. 50 dan 12 token pertama teks bertanda → skor z mengecil kira-kira sebanding akar panjang teks; teks sangat
     pendek jatuh di bawah ambang (negatif palsu);
  4. teks bertanda yang 40% atau 70% tokennya diganti token acak (tiruan suntingan berat) → skor z turun.
Skor z dihitung ulang dengan rumus z = (|s|_G − γT) / sqrt(Tγ(1−γ)) untuk mencocokkan detektor.
Watermark hanya bisa dipasang pada model yang kita jalankan sendiri; keluaran API tertutup tidak bisa.
"""
import math
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # pakai cache saja

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, WatermarkDetector, WatermarkingConfig

torch.set_num_threads(4)
REPO = "HuggingFaceTB/SmolLM2-135M"
GAMMA, DELTA = 0.25, 2.0


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO)
    model.eval()
    wm = WatermarkingConfig(greenlist_ratio=GAMMA, bias=DELTA, seeding_scheme="lefthash")
    inp = tok(["The history of the printing press"], return_tensors="pt")
    n_prompt = inp.input_ids.shape[1]

    def bangkitkan(pakai_watermark, seed):
        torch.manual_seed(seed)                       # seed dipasang sebelum sampling
        kw = dict(do_sample=True, max_new_tokens=200, min_new_tokens=200, pad_token_id=tok.eos_token_id)
        if pakai_watermark:
            kw["watermarking_config"] = wm
        with torch.no_grad():
            out = model.generate(**inp, **kw)
        return out[:, n_prompt:]                      # buang prompt: dokumentasi menyarankan begitu

    bertanda = bangkitkan(True, seed=43)
    polos = bangkitkan(False, seed=43)
    g = torch.Generator().manual_seed(7)

    def sunting(frac):                                # ganti sebagian token dengan token acak (seed tetap)
        ids = bertanda.clone()
        ganti = torch.rand(ids.shape, generator=g) < frac
        ids[ganti] = torch.randint(0, model.config.vocab_size, (int(ganti.sum()),), generator=g)
        return ids

    det = WatermarkDetector(model_config=model.config, device="cpu", watermarking_config=wm)
    print(f"model {REPO} | gamma={GAMMA} bias={DELTA} seeding=lefthash | prompt {n_prompt} token")
    print(f"{'kasus':<34}{'T':>5}{'hijau':>7}{'frak':>8}{'z':>8}{'z rumus':>9}  bertanda?")
    kasus = [("1 bertanda, 200 token", bertanda), ("2 tanpa watermark, 200 token", polos),
             ("3a bertanda, 50 token pertama", bertanda[:, :50]), ("3b bertanda, 12 token pertama", bertanda[:, :12]),
             ("4a bertanda, 40% token diganti", sunting(0.40)), ("4b bertanda, 70% token diganti", sunting(0.70))]
    for nama, ids in kasus:
        r = det(ids, return_dict=True)
        T, hijau = int(r.num_tokens_scored[0]), int(r.num_green_tokens[0])
        z_rumus = (hijau - GAMMA * T) / math.sqrt(T * GAMMA * (1 - GAMMA))
        print(f"{nama:<34}{T:>5}{hijau:>7}{float(r.green_fraction[0]):>8.3f}{float(r.z_score[0]):>8.2f}"
              f"{z_rumus:>9.2f}  {bool(r.prediction[0])}")
    print(f"waktu total {time.time() - t0:.1f} detik (satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
