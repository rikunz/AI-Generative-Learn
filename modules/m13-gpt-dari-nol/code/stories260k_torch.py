"""stories260k_torch.py — memuat checkpoint publik stories260K ke kelas GPT kursus (preset llama) dan
membuktikan paritas logit dengan inferensi numpy semantik run.c yang ditulis terpisah.

Tingkat verifikasi: [dijalankan] (inferensi CPU, < 10 detik). Modul: M13 GPT dari nol, bagian s-muat-gpt2 dan s-telusur.
Jalankan dari folder modules/m13-gpt-dari-nol/code/:
    python stories260k_torch.py
Unduhan: stories260K.pt (1.061.090 byte), stories260K.bin (1.056.540 byte), tok512.bin (6.227 byte) dari repositori
Hugging Face karpathy/tinyllamas (lisensi MIT) ke cache HF; bila sudah ada di cache, tidak mengunduh lagi.
Keluaran: ringkasan di layar + out/paritas_260k.json (vektor uji untuk LM JavaScript di labs.js).
"""
import json
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                            # root kursus
if "HF_HOME" not in os.environ and (ROOT / ".work" / "cache" / "hf").exists():
    os.environ["HF_HOME"] = str(ROOT / ".work" / "cache" / "hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(ROOT / "project"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from llm_mini.model import GPT  # noqa: E402

torch.set_num_threads(4)
REPO = "karpathy/tinyllamas"
PROMPTS = ["Once upon a time", "Tom had a red ball", "Lily and Ben were"]


def ambil(nama):
    try:                                                          # pakai cache bila sudah ada (tanpa jaringan)
        return hf_hub_download(REPO, f"stories260K/{nama}", local_files_only=True)
    except Exception:
        return hf_hub_download(REPO, f"stories260K/{nama}")


# ---------- tokenizer llama2.c (tok512.bin): BOS 1, spasi dummy, karakter/byte, merge berskor tertinggi ----------
def muat_tok(path, V=512):
    vocab, scores = [], []
    with open(path, "rb") as f:
        f.read(4)                                                 # max_token_length
        for _ in range(V):
            s, n = struct.unpack("fi", f.read(8))
            vocab.append(f.read(n).decode("utf-8", "replace"))
            scores.append(s)
    return vocab, scores


def encode(text, vocab, scores):
    look = {s: i for i, s in enumerate(vocab)}
    toks = [1] + ([look[" "]] if text else [])
    for ch in text:
        toks += [look[ch]] if ch in look else [b + 3 for b in ch.encode("utf-8")]
    while True:
        best = (-1e10, -1, -1)
        for i in range(len(toks) - 1):
            j = look.get(vocab[toks[i]] + vocab[toks[i + 1]], -1)
            if j != -1 and scores[j] > best[0]:
                best = (scores[j], j, i)
        if best[2] == -1:
            return toks
        toks[best[2]:best[2] + 2] = [best[1]]


def piece(vocab, prev, t):
    p = vocab[t]
    return p[1:] if prev == 1 and p.startswith(" ") else p


# ---------- inferensi numpy semantik run.c (independen dari kelas GPT) ----------
def runc_logits(binpath, ids):
    raw = open(binpath, "rb").read()
    dim, hid, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    V = abs(V)
    w = np.frombuffer(raw[28:], dtype=np.float32)
    o = 0

    def take(*shape):
        nonlocal o
        n = int(np.prod(shape))
        a = w[o:o + n].reshape(shape)
        o += n
        return a

    hs, kvd, rep = dim // H, dim * KV // H, H // KV
    emb, ra, wq, wk, wv, wo = take(V, dim), take(L, dim), take(L, dim, dim), take(L, kvd, dim), take(L, kvd, dim), take(L, dim, dim)
    rf, w1, w2, w3, rfin = take(L, dim), take(L, hid, dim), take(L, dim, hid), take(L, hid, dim), take(dim)
    freq = (1.0 / np.power(np.float32(10000.0), (np.arange(0, dim, 2) % hs).astype(np.float32) / np.float32(hs))).astype(np.float32)
    rms = lambda x, g: g * (x / np.sqrt(np.mean(x * x) + np.float32(1e-5)))  # noqa: E731

    def rope(v, pos):
        n = v.shape[0] // 2
        c, s = np.cos(np.float32(pos) * freq[:n]), np.sin(np.float32(pos) * freq[:n])
        out = np.empty_like(v)
        out[0::2], out[1::2] = v[0::2] * c - v[1::2] * s, v[0::2] * s + v[1::2] * c
        return out

    kc, vc = np.zeros((L, T, kvd), np.float32), np.zeros((L, T, kvd), np.float32)
    allz, att00 = [], np.zeros((len(ids), len(ids)))
    for pos, t in enumerate(ids):
        x = emb[t].copy()
        for l in range(L):
            xb = rms(x, ra[l])
            q, k, v = rope(wq[l] @ xb, pos), rope(wk[l] @ xb, pos), wv[l] @ xb
            kc[l, pos], vc[l, pos] = k, v
            z = np.empty(dim, np.float32)
            for h in range(H):
                g = h // rep
                sc = kc[l, :pos + 1, g * hs:(g + 1) * hs] @ q[h * hs:(h + 1) * hs] / np.sqrt(np.float32(hs))
                sc = np.exp(sc - sc.max())
                sc /= sc.sum()
                if l == 0 and h == 0:
                    att00[pos, :pos + 1] = sc
                z[h * hs:(h + 1) * hs] = sc @ vc[l, :pos + 1, g * hs:(g + 1) * hs]
            x = x + wo[l] @ z
            xb = rms(x, rf[l])
            a1, a3 = w1[l] @ xb, w3[l] @ xb
            x = x + w2[l] @ ((a1 / (1 + np.exp(-a1))) * a3)
        allz.append(emb @ rms(x, rfin))                         # classifier berbagi bobot dengan embedding
    return np.stack(allz), att00


def main():
    t0 = time.perf_counter()
    pt, binf, tokf = ambil("stories260K.pt"), ambil("stories260K.bin"), ambil("tok512.bin")
    ck = torch.load(pt, map_location="cpu")                       # default weights_only=True: berhasil
    print("DEFAULT LOAD OK; kunci:", sorted(ck))
    print("model_args:", ck["model_args"])
    print("iter_num:", ck["iter_num"], "| best_val_loss:", round(float(ck["best_val_loss"]), 4))
    kunci = list(ck["model"])
    print("contoh kunci:", kunci[0], "| jumlah tensor:", len(kunci))
    m = GPT.from_llama2c(pt)                                      # buang _orig_mod., sambung wq|wk|wv → c_attn
    lap = m._muat_laporan
    print(f"awalan _orig_mod. {lap['awalan_orig_mod']} | output.weight = tok_embeddings.weight {lap['output_sama_dengan_embedding']}"
          f" | angka tersimpan di .pt {lap['angka_tersimpan']} | num_params {m.num_params()}")
    mb = GPT.from_llama2c(binf)                                   # rute kedua: berkas biner run.c
    vocab, scores = muat_tok(tokf)
    hasil = []
    for p in PROMPTS:
        ids = encode(p, vocab, scores)
        with torch.no_grad():
            lg = m(torch.tensor([ids]))[0][0]                     # (T, 512)
            lgb = mb(torch.tensor([ids]))[0][0]
        ref, att00 = runc_logits(binf, ids)
        d = float(np.abs(lg.numpy() - ref).max())
        dpt_bin = float((lg - lgb).abs().max())
        pr = torch.softmax(lg[-1], -1)
        top = torch.topk(pr, 10)
        top10 = [{"id": int(i), "piece": vocab[int(i)], "prob": round(float(v), 6), "logit": round(float(lg[-1, i]), 5)}
                 for v, i in zip(top.values, top.indices)]
        arg = [vocab[int(lg[k].argmax())] for k in range(len(ids))]          # piece mentah (spasi awal terlihat)
        print(f"{p!r:22} {ids}  max|d| vs numpy run.c {d:.2e} | .pt vs .bin {dpt_bin:.1e} | "
              f"top: {top10[0]['piece']!r} {top10[0]['prob']:.6f}, {top10[1]['piece']!r} {top10[1]['prob']:.6f}")
        hasil.append({"prompt": p, "ids": ids, "maxdiff_vs_numpy_runc": d, "top10": top10, "argmax_per_posisi": arg,
                      "logits_last": [round(float(v), 5) for v in lg[-1]],
                      "attn_l0_h0": [[round(float(v), 4) for v in row[:k + 1]] for k, row in enumerate(att00)]})
    print("argmax per posisi 'Tom had a red ball':", hasil[1]["argmax_per_posisi"])
    print("attention lapis 0 head 0, 'Once upon a time':", hasil[0]["attn_l0_h0"])
    (HERE / "out").mkdir(exist_ok=True)
    json.dump({"_sumber": "stories260k_torch.py (M13), torch " + torch.__version__, "prompt": hasil},
              open(HERE / "out" / "paritas_260k.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"tulis out/paritas_260k.json | {time.perf_counter() - t0:.1f} detik")


if __name__ == "__main__":
    main()
