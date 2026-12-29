"""Ekstrak peta attention GPT-2 small → aset kursus assets/models/gpt2-attn.js (M10).

[dijalankan] Inferensi CPU saja, bukan training. Model: openai-community/gpt2 (lisensi MIT),
revisi 607a30d783dfa663caf39e06633721c8d4cfcd7e, transformers 5.27.1, torch 2.16.0+cpu.

Jalankan dari folder modules/m10-self-attention/ (model dibaca dari cache .work/cache/hf):
    set HF_HUB_OFFLINE=1
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\ekstrak_attention_gpt2.py            # tulis aset + cek
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\ekstrak_attention_gpt2.py --check    # cek saja, tanpa menulis

Isi aset (resep R10 §7.2):
  - 16 kalimat terkurasi, <|endoftext|> (id 50256) di depan sebagai token awal;
  - untuk tiap kalimat: segitiga bawah attention 12 layer × 12 head, uint8 = round(255·a), urutan l → h → i → j;
  - skor 5 pola per head (token sebelumnya, token pertama, diri sendiri, induksi, duplikat) pada 8 barisan acak berulang;
  - kontribusi langsung tiap head ke logit(" Mary") − logit(" John") pada prompt IOI (skala ln_f dibekukan).

Catatan WAJIB transformers v5: tanpa attn_implementation="eager", output_attentions=True mengembalikan tuple kosong.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "openai-community/gpt2"
REVISI = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
ROOT = Path(__file__).resolve().parents[3]          # akar proyek kursus

# 16 kalimat (salinan persis sidecar R10 `gpt2_attn_kalimat`; jangan diubah agar vektor uji berlaku)
KALIMAT = [
    ("koreferensi", "The animal didn't cross the street because it was too tired."),
    ("ioi", "When Mary and John went to the store, John gave a drink to"),
    ("induksi", "The quick brown fox jumps over the lazy dog. The quick brown fox jumps"),
    ("nama-berulang", "Alice met Bob at the park, and later Alice thanked Bob."),
    ("hari", "Monday, Tuesday, Wednesday, Thursday, Friday"),
    ("angka", "1, 2, 3, 4, 5, 6, 7, 8"),
    ("kesesuaian", "The keys to the old wooden cabinet are on the table."),
    ("kutip", "She said, \"I will come back tomorrow,\" and then she left."),
    ("kode", "for i in range(10):\n    print(i)"),
    ("daftar", "I bought apples, bananas, oranges, and grapes at the market."),
    ("bahasa-mini", "budi membeli buku . dia membaca buku itu ."),
    ("indonesia", "Kucing itu tidur di atas kursi karena lelah."),
    ("ibukota", "The capital of France is Paris, and the capital of Japan is"),
    ("fakta", "Water boils at 100 degrees Celsius at sea level."),
    ("panjang", "After the long meeting ended, the tired engineers finally went home to rest."),
    ("pengulangan-acak", "zebra piano cloud seven river lamp zebra piano cloud seven river"),
]

# vektor uji R10 §7.2 (sidecar `gpt2_vektor_uji`): (kalimat, "layer.head", posisi query, baris uint8 kolom 0..i)
UJI = [
    ("panjang", "4.11", 9, [0, 0, 0, 0, 0, 0, 0, 0, 255, 0]),
    ("induksi", "5.5", 12, [8, 0, 0, 232, 1, 0, 0, 0, 0, 13, 0, 0, 0]),
    ("induksi", "6.9", 12, [107, 0, 0, 142, 0, 0, 0, 0, 0, 5, 0, 0, 0]),
    ("nama-berulang", "3.0", 10, [25, 224, 0, 0, 0, 1, 0, 0, 0, 0, 5]),
    ("ioi", "9.9", 14, [46, 4, 170, 1, 18, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0]),
    ("ioi", "10.7", 14, [9, 1, 210, 4, 17, 0, 1, 1, 0, 1, 7, 1, 1, 0, 3]),
    ("ioi", "8.6", 14, [34, 0, 8, 1, 8, 0, 0, 1, 1, 0, 201, 0, 1, 1, 0]),
    ("pengulangan-acak", "5.5", 10, [8, 1, 0, 2, 244, 0, 0, 0, 0, 0, 1]),
    ("fakta", "5.7", 6, [137, 4, 23, 16, 6, 12, 56]),
]
DLA_ACUAN = {"9.9": 2.125, "9.6": 2.105, "10.0": 0.838, "10.7": -2.248, "11.10": -0.803}   # R10 §2.8


def muat():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISI)
    # WAJIB "eager": dengan default "sdpa", out.attentions == () tanpa peringatan yang jelas
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISI, attn_implementation="eager").eval()
    return tok, model


@torch.no_grad()
def peta(model, ids):
    """ids → array (12 layer, 12 head, T, T); setiap baris berjumlah 1."""
    out = model(torch.tensor([ids]), output_attentions=True)
    assert len(out.attentions) == 12, "attentions kosong: model harus dimuat dengan attn_implementation='eager'"
    return torch.stack(out.attentions)[:, 0].double().numpy()


def segitiga_uint8(A):
    """Ambil j ≤ i untuk tiap (l, h, i); urutan l → h → i → j; kuantisasi round(255·a)."""
    L, H, T, _ = A.shape
    ii, jj = np.tril_indices(T)
    q = np.clip(np.rint(A[:, :, ii, jj] * 255), 0, 255).astype(np.uint8)    # (L, H, T(T+1)/2)
    galat = float(np.abs(q / 255.0 - A[:, :, ii, jj]).max())
    return q.reshape(-1), galat


def skor_head(model, bos):
    """Skor pola per head pada 8 barisan [BOS] + r + r, r = 25 token acak (resep R10 §5.4)."""
    rng = np.random.default_rng(1948)
    N, n_seq = 25, 8
    S = {k: np.zeros((12, 12)) for k in ("prev", "first", "diag", "induction", "duplicate")}
    for _ in range(n_seq):
        r = rng.integers(1000, 40000, size=N).tolist()
        ids = [bos] + r + r
        A = peta(model, ids)
        T = len(ids)
        kedua = range(N + 1, T)                       # posisi di salinan kedua
        S["induction"] += np.mean([A[:, :, t, t - N + 1] for t in kedua], axis=0)
        S["duplicate"] += np.mean([A[:, :, t, t - N] for t in kedua], axis=0)
        S["prev"] += np.mean([A[:, :, t, t - 1] for t in range(2, T)], axis=0)
        S["first"] += np.mean([A[:, :, t, 0] for t in range(2, T)], axis=0)
        S["diag"] += np.mean([A[:, :, t, t] for t in range(2, T)], axis=0)
    return {k: v / n_seq for k, v in S.items()}


@torch.no_grad()
def dla_ioi(tok, model, bos):
    """Kontribusi langsung tiap head (posisi akhir) ke logit(' Mary') − logit(' John'), skala ln_f dibekukan."""
    ids = [bos] + tok("When Mary and John went to the store, John gave a drink to")["input_ids"]
    z, pra = {}, {}
    kait = [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(
        lambda mod, inp, l=l: z.__setitem__(l, inp[0][0].clone())) for l in range(12)]
    kait.append(model.transformer.ln_f.register_forward_pre_hook(lambda mod, inp: pra.__setitem__("x", inp[0][0].clone())))
    logits = model(torch.tensor([ids])).logits[0, -1]
    for k in kait:
        k.remove()
    lnf = model.transformer.ln_f
    x = pra["x"][-1]
    sigma = torch.sqrt(x.var(unbiased=False) + lnf.eps)            # skala LayerNorm akhir, dibekukan
    mary, john = tok(" Mary")["input_ids"][0], tok(" John")["input_ids"][0]
    arah = model.lm_head.weight[mary] - model.lm_head.weight[john]  # W_U[Mary] − W_U[John]
    hasil = {}
    for l in range(12):
        W = model.transformer.h[l].attn.c_proj.weight                # Conv1D: (in = 768, out = 768)
        for h in range(12):
            c = z[l][-1, h * 64:(h + 1) * 64] @ W[h * 64:(h + 1) * 64, :]   # keluaran head h · W_O^(h)
            c = (c - c.mean()) / sigma * lnf.weight                         # LayerNorm akhir (pusat, skala, γ)
            hasil[f"{l}.{h}"] = float(c @ arah)
    p = torch.softmax(logits, -1)
    return hasil, float(logits[mary] - logits[john]), float(p[mary]), float(p[john])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "models" / "gpt2-attn.js"))
    ap.add_argument("--check", action="store_true", help="hanya cek vektor uji, tidak menulis aset")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    tok, model = muat()
    bos = tok.eos_token_id                                          # 50256 <|endoftext|>
    print(f"model dimuat {time.time() - t0:.1f} s; parameter {sum(p.numel() for p in model.parameters()):,}; "
          f"attn_implementation={model.config._attn_implementation}")

    # 0) bukti jebakan: model default (sdpa) memberi tuple kosong
    m_sdpa = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISI).eval()
    with torch.no_grad():
        o = m_sdpa(torch.tensor([[bos, 464]]), output_attentions=True)
    print(f"default {m_sdpa.config._attn_implementation}: len(out.attentions) = {len(o.attentions)}")
    del m_sdpa

    t1 = time.time()
    kal, peta_kal, total, galat_maks = [], {}, 0, 0.0
    for key, text in KALIMAT:
        ids = [bos] + tok(text)["input_ids"]
        A = peta(model, ids)
        peta_kal[key] = A
        q, galat = segitiga_uint8(A)
        total += q.size
        galat_maks = max(galat_maks, galat)
        toks = [tok.decode([i]) for i in ids]
        kal.append({"key": key, "text": text, "T": len(ids), "tokens": toks,
                    "data": base64.b64encode(q.tobytes()).decode("ascii")})
        print(f"  {key:17s} T={len(ids):2d}  byte={q.size:6d}  galat_maks={galat:.5f}")
    print(f"16 kalimat {time.time() - t1:.1f} s; total uint8 = {total:,} byte; galat dekuantisasi maks = {galat_maks:.5f} (1/510 = {1/510:.5f})")

    # 1) vektor uji R10 §7.2
    lolos = 0
    for key, lh, i, exp in UJI:
        l, h = map(int, lh.split("."))
        row = [int(v) for v in np.rint(peta_kal[key][l, h, i, :i + 1] * 255)]
        ok = row == exp
        lolos += ok
        print(f"  uji {key:16s} {lh:>5s} i={i:2d}: {'cocok' if ok else 'BEDA'} {row if not ok else ''}")
    print(f"vektor uji: {lolos}/{len(UJI)} identik dengan sidecar R10")

    # 2) kausalitas: baris ' it' head 4.3 sama untuk 'tired' dan 'wide'
    A_tired = peta_kal["koreferensi"]
    A_wide = peta(model, [bos] + tok("The animal didn't cross the street because it was too wide.")["input_ids"])
    print(f"head 4.3, ' it' → ' animal': tired {A_tired[4, 3, 9, 2]:.4f} | wide {A_wide[4, 3, 9, 2]:.4f} | "
          f"selisih maks baris ' it' semua head = {np.abs(A_tired[:, :, 9, :10] - A_wide[:, :, 9, :10]).max():.1e}")

    # 3) skor pola head
    t2 = time.time()
    S = skor_head(model, bos)
    for k in ("prev", "induction", "duplicate", "first", "diag"):
        M = S[k]
        urut = np.dstack(np.unravel_index(np.argsort(-M.ravel()), M.shape))[0][:4]
        print(f"  {k:9s} teratas: " + ", ".join(f"{l}.{h}={M[l, h]:.3f}" for l, h in urut))
    print(f"skor head {time.time() - t2:.1f} s")

    # 4) DLA IOI
    dla, ld, pm, pj = dla_ioi(tok, model, bos)
    print(f"IOI: logit(Mary) − logit(John) = {ld:.3f}; P(Mary) = {pm:.3f}; P(John) = {pj:.4f}")
    for lh, ref in DLA_ACUAN.items():
        print(f"  DLA {lh:>5s} = {dla[lh]:+.3f}  (R10: {ref:+.3f})")

    if a.check:
        return
    aset = {
        "format": "gpt2-attn-v1",
        "meta": {
            "model": MODEL, "revisi": REVISI, "parameter": 124439808, "lisensi": "MIT",
            "dibuat": "2026-12-25", "skrip": "modules/m10-self-attention/code/ekstrak_attention_gpt2.py",
            "pustaka": f"torch {torch.__version__}, transformers 5.27.1, attn_implementation='eager', CPU",
            "konvensi": "token awal <|endoftext|> (50256); data = base64 uint8 round(255·a), segitiga bawah, "
                        "urutan l → h → i → j; offset (l·12 + h)·T(T+1)/2 + i(i+1)/2 + j",
        },
        "layers": 12, "heads": 12, "bos": True,
        "quant": {"type": "uint8", "scale": 1 / 255},
        "sentences": kal,
        "scores": {
            "_resep": "8 barisan [BOS] + r + r, r = 25 token acak numpy default_rng(1948).integers(1000, 40000); "
                      "prev = bobot ke t−1, first = ke posisi 0, diag = ke diri sendiri (t ≥ 2); "
                      "induction = ke t−N+1, duplicate = ke t−N (salinan kedua); indeks = layer·12 + head",
            **{k: [round(float(v), 3) for v in S[k].reshape(-1)] for k in ("prev", "first", "diag", "induction", "duplicate")},
        },
        "ioi": {
            "prompt": "When Mary and John went to the store, John gave a drink to",
            "logit_diff": round(ld, 3), "p_mary": round(pm, 3), "p_john": round(pj, 4),
            "io": 2, "s1": 4, "s2": 10, "end": 14,
            "dla": [round(dla[f"{l}.{h}"], 3) for l in range(12) for h in range(12)],
        },
    }
    js = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
    kepala = ("/* gpt2-attn — peta attention GPT-2 small (openai-community/gpt2, lisensi MIT) untuk 16 kalimat terkurasi,\n"
              "   semua 12 layer × 12 head, segitiga bawah uint8. Hasil inferensi CPU, bukan training. Plus skor pola head\n"
              "   dan kontribusi langsung head pada prompt IOI. Rincian: gpt2-attn.NOTICE.md.\n"
              "   Dibuat oleh modules/m10-self-attention/code/ekstrak_attention_gpt2.py; dipakai M10 (dan M17). */\n")
    teks = kepala + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\nV.assets['gpt2-attn'] = " + js + ";\n})();\n"
    out = Path(a.out)
    out.write_text(teks, encoding="utf-8")
    print(f"tulis {out} : {out.stat().st_size:,} byte; SHA-256 JSON {hashlib.sha256(js.encode('utf-8')).hexdigest()}")
    print(f"total waktu {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
