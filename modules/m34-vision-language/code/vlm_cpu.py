"""vlm_cpu.py — inferensi CPU SmolVLM-256M-Instruct: token gambar, hidden state, logit lens, attention, jawaban. [dijalankan]

Model : HuggingFaceTB/SmolVLM-256M-Instruct (Apache-2.0), revisi d039ab0d4b9311b617e8ffec1d06c8464364aeb3, 513 MB (BF16) sekali unduh.
Mesin : CPU, float32 (±1 GB RAM), torch.set_num_threads(4). Dua bagian dijalankan sebagai dua proses agar tiap proses < 3 menit:
  --bagian ekstraksi : attention eager TANPA ubin (64 token gambar), satu forward prompt + jawaban tetap
                       -> keluaran/vlm_ekstraksi.json + keluaran/gambar/*.png
  --bagian jawaban   : generasi greedy 8 pertanyaan (sdpa; dua di antaranya dengan ubin) -> keluaran/vlm_jawaban.json
Eager + ubin (17 ubin) butuh 17 x 12 head x 1024^2 x 4 byte = 855.638.016 byte untuk satu matriks attention encoder,
jadi rekaman attention selalu memakai do_image_splitting=False.

Pemakaian (dari folder modul; HF_HUB_OFFLINE=1 bila model sudah ada di cache):
  python code/vlm_cpu.py --bagian ekstraksi
  python code/vlm_cpu.py --bagian jawaban
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gambar_lab import NAMA, buat_gambar, folder_keluaran, komposisi_sel  # noqa: E402

torch.set_num_threads(4)
MID = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
OUT = folder_keluaran()
TANYA = "Describe this image in one sentence."
JAWAB = " In this image we can see a house and the sun."          # jawaban greedy model sendiri (lihat bagian jawaban)
KATA = [" house", " sun", " door", " roof", " grass", " sky", " yellow", " red", " green", " blue", " brown", " cat", " car", " tree",
        " dog", " the", " a", " and", " of", ".", ",", " image", " picture", " circle", " square", " triangle", " window", " cloud", " water", " book"]
LAYER = list(range(31))                       # hidden_states: 0 = embedding/connector, 30 = sesudah norm akhir
SASARAN = [" sun", " Sun", " door", " house", " roof", " grass", " sky", " Sky", " yellow"]   # kata isi untuk peta peluang logit lens


def prompt_untuk(proc, tanya):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": tanya}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True)


def pca3(X):
    """PCA 3 komponen lewat SVD; tanda tiap komponen dibakukan (pusat token gambar di sisi positif)."""
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    P = (X - mu) @ Vt[:3].T
    for k in range(3):
        if P[:64, k].mean() < 0:
            P[:, k] *= -1
    return P, (S ** 2 / (S ** 2).sum())[:3]


def unit(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def ekstraksi():
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MID, revision=REV)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MID, revision=REV, dtype=torch.float32, attn_implementation="eager").eval()
    m = model.model
    t_muat = time.time() - t0
    print(f"model {type(model).__name__} | parameter {sum(p.numel() for p in model.parameters()):,} | muat {t_muat:.1f} s")

    # peta pixel shuffle: masukkan indeks patch 0..1023 lewat fungsi resmi -> token k memuat blok 4x4 patch mana?
    ps = m.connector.pixel_shuffle(torch.arange(1024, dtype=torch.float32).view(1, 1024, 1), 4)[0].long().numpy()
    print("pixel shuffle: token 0 <- patch", ps[0].tolist(), "| token 1 baris", sorted({int(v) // 32 for v in ps[1]}), "kolom", sorted({int(v) % 32 for v in ps[1]}))

    gambar = buat_gambar()
    os.makedirs(os.path.join(OUT, "gambar"), exist_ok=True)
    for n in NAMA:
        gambar[n].save(os.path.join(OUT, "gambar", n + ".png"), optimize=True)
    img = gambar["rumah_matahari"]
    x = proc(text=prompt_untuk(proc, TANYA) + JAWAB, images=[img], return_tensors="pt", do_image_splitting=False)
    ids = x["input_ids"][0]
    T = ids.shape[0]
    toks = tok.convert_ids_to_tokens(ids.tolist())
    img_id = tok.convert_tokens_to_ids("<image>")
    ip = (ids == img_id).nonzero().flatten().tolist()
    tp = list(range(ip[-1] + 2, T))                         # teks sesudah gambar (tanpa <fake_token_around_image>)
    print(f"input_ids {tuple(x['input_ids'].shape)} | pixel_values {tuple(x['pixel_values'].shape)} | posisi <image> {ip[0]}..{ip[-1]} ({len(ip)}) | teks sesudah gambar {len(tp)} posisi")

    cap = {}
    hook = m.connector.register_forward_hook(lambda mod, i, o: cap.update(c=o))
    t1 = time.time()
    with torch.no_grad():
        out = model(**x, output_attentions=True, output_hidden_states=True)
    hook.remove()
    t_fwd = time.time() - t1
    hs = [h[0].numpy() for h in out.hidden_states]
    img_vec = cap["c"].reshape(-1, cap["c"].shape[-1]).numpy()
    print(f"connector {tuple(cap['c'].shape)} | hidden_states {len(hs)} x {tuple(out.hidden_states[0].shape)} | attentions {len(out.attentions)} x {tuple(out.attentions[0].shape)} | forward {t_fwd:.1f} s")
    print("maks |h0[<image>] - keluaran connector| =", float(np.abs(hs[0][ip] - img_vec).max()))

    E = m.text_model.get_input_embeddings().weight.detach().numpy()
    n_img, n_voc = np.linalg.norm(img_vec, axis=1), np.linalg.norm(E, axis=1)
    print("norma token gambar: rata2 %.3f min %.3f maks %.3f | norma embedding vocabulary: rata2 %.3f median %.3f"
          % (n_img.mean(), n_img.min(), n_img.max(), n_voc.mean(), np.median(n_voc)))
    C = unit(img_vec) @ unit(E).T                            # (64, 49.280)
    top5 = np.argsort(-C, axis=1)[:, :5]
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, E.shape[0], 2000), rng.integers(0, E.shape[0], 2000)
    En = unit(E)
    print("cosine token gambar -> vocabulary: rata2 maksimum per token %.4f, maksimum global %.4f | teks-teks acak %.4f | gambar-gambar %.4f"
          % (C.max(1).mean(), C.max(), float((En[a] * En[b]).sum(1).mean()), float((unit(img_vec) @ unit(img_vec).T)[np.triu_indices(64, 1)].mean())))
    kid = [tok.encode(w, add_special_tokens=False) for w in KATA]
    assert all(len(k) == 1 for k in kid), "semua kata harus satu token"
    kid = [k[0] for k in kid]
    W = E[kid]
    Ck = unit(img_vec) @ unit(W).T
    top5k = np.argsort(-Ck, axis=1)[:, :5]

    per_layer, pca = [], {}
    for L in LAYER:
        I, Tt = hs[L][ip], hs[L][tp]
        cm = lambda A, B: float((unit(A) @ unit(B).T).mean())
        per_layer.append([L, round(float(np.linalg.norm(I, axis=1).mean()), 4), round(float(np.linalg.norm(Tt, axis=1).mean()), 4),
                          round(cm(I, Tt), 4), round(cm(Tt, Tt), 4), round(cm(I, I), 4)])
        pembanding = W if L == 0 else Tt                     # layer 0: 30 kata kamus; layer > 0: posisi teks prompt
        for mode in (("mentah", "dinormalisasi") if L == 0 else ("dinormalisasi",)):
            X = np.vstack([I, pembanding])
            if mode == "dinormalisasi":
                X = unit(X)
            P, ev = pca3(X)
            ci, ct = P[:64].mean(0), P[64:].mean(0)
            pca[f"{L}_{mode}"] = {"xyz": np.round(P, 4).tolist(), "ev": [round(float(v), 4) for v in ev],
                                   "jarak_pusat": round(float(np.linalg.norm(ci - ct)), 3),
                                   "sebaran_gambar": round(float(np.linalg.norm(P[:64] - ci, axis=1).mean()), 3),
                                   "sebaran_pembanding": round(float(np.linalg.norm(P[64:] - ct, axis=1).mean()), 3)}
    print("layer | norma gambar | norma teks | cos gambar-teks | cos teks-teks | cos gambar-gambar")
    for r in per_layer:
        if r[0] % 5 == 0:
            print("  ", r)
    for k in ("0_mentah", "0_dinormalisasi"):
        q = pca[k]
        print(f"PCA {k}: rasio varians {q['ev']} | jarak pusat {q['jarak_pusat']} | sebaran gambar {q['sebaran_gambar']} vs kata {q['sebaran_pembanding']}")

    # logit lens: norm akhir + lm_head pada hidden state posisi gambar
    fn, Wl = m.text_model.norm, model.lm_head.weight.detach()
    h30 = out.hidden_states[30][0, ip]
    pasca_norm = torch.allclose(out.logits[0, ip], h30 @ Wl.T, atol=1e-3)
    print("hidden_states[30] sudah melewati norm akhir (logits = lm_head(h30))?", pasca_norm)
    sid = [tok.encode(w, add_special_tokens=False)[0] for w in SASARAN]
    lens, lens_p, lens_sasaran = [], [], []
    with torch.no_grad():
        for L in LAYER:
            h = out.hidden_states[L][0, ip]
            lg = (h if (L == 30 and pasca_norm) else fn(h)) @ Wl.T   # L30 sudah dinormalisasi: jangan dinormalisasi lagi
            pr = torch.softmax(lg, -1)
            top = lg.argmax(-1)
            lens.append([tok.decode([int(t)]) for t in top])
            lens_p.append([round(float(pr[k, t]), 4) for k, t in enumerate(top)])
            lens_sasaran.append(np.round(pr[:, sid].numpy(), 5).tolist())                  # (64, 9)
        lens_ganda = [tok.decode([int(t)]) for t in (fn(h30) @ Wl.T).argmax(-1)]   # cara riset R34: norm diterapkan lagi pada L30
    isi = lambda w: w.strip().lower() in ("sun", "yellow", "house", "door", "roof", "red", "grass", "green", "sky", "blue")
    for L in (28, 30):
        print(f"logit lens L{L} top-1 (kata isi):", [(k, k // 8, k % 8, lens[L][k]) for k in range(64) if isi(lens[L][k])])
    print("logit lens L30 bila norm akhir diterapkan dua kali (cara riset):", [(k, k // 8, k % 8, w) for k, w in enumerate(lens_ganda) if isi(w)])
    for L in (25, 28, 30):
        P = np.array(lens_sasaran[L])
        print(f"peluang logit lens L{L}:", ", ".join(f"{SASARAN[j].strip()!r} maks {P[:, j].max():.4f} di sel {int(P[:, j].argmax())} ({int(P[:, j].argmax()) // 8},{int(P[:, j].argmax()) % 8})" for j in range(len(SASARAN))))

    # attention: 13 posisi query (':' sebelum jawaban + 12 token jawaban) -> 64 posisi gambar, 30 layer x 9 head
    att = torch.stack([a_[0] for a_ in out.attentions]).numpy()        # (30, 9, T, T)
    q0 = ip[-1] + 1 + toks[ip[-1] + 1:].index("ĠIn") - 1               # posisi ':' tepat sebelum jawaban
    Q = list(range(q0, T))
    A = att[:, :, Q][:, :, :, ip]                                       # (30, 9, 13, 64)
    massa_img = att[:, :, Q][:, :, :, ip].sum(-1)                       # (30, 9, 13)
    massa_bos = att[:, :, Q, 0]                                         # (30, 9, 13)
    for kata in ("Ġhouse", "Ġsun"):
        p = Q[0] + 1 + [toks[q] for q in Q[1:]].index(kata)
        for qpos, lab in ((p - 1, "prediktor"), (p, "kata")):
            k = Q.index(qpos)
            peta = A[:, :, k].mean(1).mean(0)                           # rata-rata head lalu layer
            print(f"{kata} [{lab} pos {qpos} '{toks[qpos]}'] massa ke gambar {float(massa_img[:, :, k].mean()):.4f} | puncak sel {int(peta.argmax())} "
                  f"= ({int(peta.argmax()) // 8},{int(peta.argmax()) % 8}) | tiga teratas {np.argsort(-peta)[:3].tolist()} | massa ke token pertama {float(massa_bos[:, :, k].mean()):.4f}")
    nama_wil, komp = komposisi_sel(img)
    keluar = {
        "model": MID, "revisi": REV, "lisensi": "Apache-2.0", "prompt_tanya": TANYA, "jawaban_tetap": JAWAB.strip(),
        "token": toks, "posisi_gambar": [ip[0], ip[-1]], "posisi_teks": [tp[0], tp[-1]], "query": Q,
        "norma_gambar": np.round(n_img, 3).tolist(), "norma_vocab": [round(float(n_voc.mean()), 3), round(float(np.median(n_voc)), 3)],
        "cos_vocab_top5": [[[tok.decode([int(j)]), round(float(C[k, j]), 4)] for j in top5[k]] for k in range(64)],
        "kata": KATA, "norma_kata": np.round(np.linalg.norm(W, axis=1), 3).tolist(),
        "cos_kata_top5": [[[KATA[j], round(float(Ck[k, j]), 4)] for j in top5k[k]] for k in range(64)],
        "statistik": {"cos_vocab_maks_rata2": round(float(C.max(1).mean()), 4), "cos_vocab_maks_global": round(float(C.max()), 4),
                      "cos_teks_acak": round(float((En[a] * En[b]).sum(1).mean()), 4)},
        "per_layer": per_layer, "pca": pca, "logit_lens": lens, "logit_lens_p": lens_p, "sasaran": SASARAN, "logit_lens_sasaran": lens_sasaran,
        "logit_lens_L30_norm_ganda": lens_ganda, "hs30_pasca_norm": bool(pasca_norm),
        "atensi": np.round(A, 6).tolist(), "massa_gambar": np.round(massa_img, 5).tolist(), "massa_token_pertama": np.round(massa_bos, 5).tolist(),
        "wilayah": nama_wil, "komposisi_sel": komp,
        "waktu": {"muat_s": round(t_muat, 1), "forward_s": round(t_fwd, 1)},
    }
    with open(os.path.join(OUT, "vlm_ekstraksi.json"), "w", encoding="utf-8") as f:
        json.dump(keluar, f, ensure_ascii=False)
    print(f"total {time.time() - t0:.1f} s | tersimpan vlm_ekstraksi.json dan gambar/ di {OUT}")


def jawaban():
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MID, revision=REV)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(MID, revision=REV, dtype=torch.float32).eval()   # sdpa: aman untuk ubin
    print(f"muat {time.time() - t0:.1f} s")
    gambar = buat_gambar()
    soal = [("rumah_matahari", TANYA, False, 40), ("rumah_matahari", "Is there a cat in the image? Answer yes or no.", False, 5),
            ("rumah_matahari", "Is there a house in the image? Answer yes or no.", False, 5),
            ("tujuh_titik", "How many blue circles are in the image? Answer with a number.", False, 8),
            ("teks_halo", "What text is written in the image?", False, 15), ("teks_halo", "What text is written in the image?", True, 15),
            ("grafik_batang", "What is the value of bar B in the chart? Answer with a number.", False, 8),
            ("lingkaran_merah", "What shape and color is in the image?", False, 15)]
    hasil = []
    for (nama, tanya, ubin, n) in soal:
        x = proc(text=prompt_untuk(proc, tanya), images=[gambar[nama]], return_tensors="pt", do_image_splitting=ubin)
        n_img = int((x["input_ids"][0] == tok.convert_tokens_to_ids("<image>")).sum())
        t1 = time.time()
        with torch.no_grad():
            g = model.generate(**x, max_new_tokens=n, do_sample=False)
        ans = tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"[{nama} | ubin={ubin} | {n_img} token gambar | {time.time() - t1:.1f} s] {tanya}\n    -> {ans!r}")
        hasil.append({"gambar": nama, "ubin": ubin, "token_gambar": n_img, "tanya": tanya, "jawab": ans})
    with open(os.path.join(OUT, "vlm_jawaban.json"), "w", encoding="utf-8") as f:
        json.dump(hasil, f, ensure_ascii=False, indent=1)
    print(f"total {time.time() - t0:.1f} s | tersimpan vlm_jawaban.json di {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bagian", choices=["ekstraksi", "jawaban"], required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ekstraksi() if a.bagian == "ekstraksi" else jawaban()
