r"""Ekstraksi fitur SAE publik GPT-2 small -> aset kursus `sae-fitur-publik` (lab-penjelajah-fitur, M42).

Tingkat verifikasi: [dijalankan] (CPU 4 thread, ±60 dtk dengan cache korpus; ±185 dtk bila korpus dibangkitkan ulang).

Isi:
  * model  : GPT-2 small (openai-community/gpt2, MIT) lewat TransformerLens 4.5.0 TransformerBridge, mode kompatibilitas
             (fold_ln + center_writing_weights + center_unembed). `HookedTransformer` sudah DIHAPUS di TransformerLens 4.0.
  * SAE    : jbloom/GPT2-Small-SAEs-Reformatted, rilis sae-lens "gpt2-small-res-jb", id "blocks.8.hook_resid_pre"
             (MIT, d_in 768, d_sae 24.576) lewat sae-lens 6.59.1. `SAE.from_pretrained` kini mengembalikan HANYA objek SAE.
  * korpus : 144 lanjutan GPT-2 dari 48 prompt tulisan riset sendiri (bebas lisensi pihak ketiga). Disimpan sebagai cache
             JSON agar run berikutnya cepat dan identik.
  * keluaran: 65 latent SAE (45 acak, 15 "bersih", 5 "padat") + 10 neuron MLP lapis 7 sebagai pembanding, tiap unit dengan
             contoh pengaktif teratas, histogram, frekuensi, dan token yang didorong/ditekan (W_dec[i] · W_U).

Venv: sae-lens dan transformer-lens bentrok dengan pin transformers 5.27.1 venv bersama kursus, jadi skrip ini dijalankan
di venv terpisah (riset memakai .work/scratch/riset-M42/venv: torch 2.16.0+cpu, sae-lens 6.59.1, transformer-lens 4.5.0,
transformers 5.23.0). Perintah lengkap ada di code/README.md.

Pemakaian (dari folder modul):
    python code/ekstrak_fitur_sae.py                 # ekstraksi + kemas aset
    python code/ekstrak_fitur_sae.py --kemas-saja    # hanya kemas ulang JSON + label tafsiran menjadi aset JS
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                    # root proyek kursus
SCRATCH = ROOT / ".work" / "scratch" / "build-M42"
ASET = ROOT / "assets" / "models" / "sae-fitur-publik.js"
LABEL = HERE / "label_tafsiran.json"

PROMPTS = ["The capital of Indonesia is", "In 1945, the people of", "def fibonacci(n):\n    ", "import numpy as np\nimport", "<html>\n<head>\n<title>",
           "The recipe calls for two cups of", "Breaking news: the stock market", "Dear Sir or Madam,\n\nI am writing to", "1, 2, 3, 4, 5,", "My favorite football team",
           "The patient was diagnosed with", "Once upon a time, in a small village,", "The Prime Minister said on Tuesday that", "To install the package, run", "She felt so happy that she",
           "He was angry because", "The weather in Jakarta today is", "The function returns a list of", "According to the study, researchers found", "The price of rice rose by",
           "Q: What is the boiling point of water?\nA:", "The court ruled that the defendant", "Click here to subscribe to our newsletter", "The volcano erupted, sending ash", "The quick brown fox",
           "Mount Bromo is located in", "The algorithm has a time complexity of", "Thank you for your order. Your package", "The movie was terrible because", "The cat sat on the",
           "Lebaran is a holiday when", "The temperature dropped to minus", "SELECT name, age FROM users WHERE", "The new phone features", "The soldiers marched toward",
           "The chemical formula for water is", "Bali is famous for its", "The meeting is scheduled for Monday at", "\"I love you,\" she whispered", "The company's revenue in 2019 was",
           "The rules of chess state that", "The museum opened its doors in", "The river flows through the city of", "The president of the United States", "If you have any questions, please",
           "The first step is to preheat the oven to", "The researchers trained a neural network to", "My grandmother always told me"]
BAD = re.compile(r"\b(fuck|shit|nigg|rape|porn|sex|kill (him|her|them)|nazi|terror)\w*", re.I)   # filter kasar; contoh tetap dibaca manusia


def ekstrak(korpus_path: Path, out_json: Path) -> dict:
    os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")              # pakai cache lokal; hapus baris ini untuk mengunduh (±650 MB)
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    torch.set_num_threads(4)
    t0 = time.time()
    T = lambda: f"{time.time() - t0:.0f}s"

    # 1) korpus: lanjutan GPT-2 (cache JSON; dibangkitkan sekali dengan seed tetap)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    seqs, dropped = [], 0
    if korpus_path.exists():
        seqs = json.loads(korpus_path.read_text(encoding="utf-8"))
    else:
        from transformers import GPT2LMHeadModel
        hf = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
        for i, p in enumerate(PROMPTS):
            ids = tok(p, return_tensors="pt").input_ids
            torch.manual_seed(1000 + i)
            with torch.no_grad():
                out = hf.generate(ids, do_sample=True, top_k=40, temperature=0.9, max_new_tokens=48,
                                  num_return_sequences=3, pad_token_id=tok.eos_token_id)
            for o in out:
                o = o.tolist()
                if tok.eos_token_id in o[ids.shape[1]:]:
                    o = o[: ids.shape[1] + o[ids.shape[1]:].index(tok.eos_token_id)]
                if BAD.search(tok.decode(o)):
                    dropped += 1
                    continue
                seqs.append([tok.eos_token_id] + o)        # BOS = <|endoftext|>, seperti to_tokens TransformerLens
        korpus_path.parent.mkdir(parents=True, exist_ok=True)
        korpus_path.write_text(json.dumps(seqs), encoding="utf-8")
        del hf
    print("korpus:", len(seqs), "urutan,", sum(len(s) - 1 for s in seqs), "token (tanpa BOS); dibuang:", dropped, T())

    # 2) model + SAE
    from transformer_lens.model_bridge import TransformerBridge   # transformer_lens.HookedTransformer -> ImportError di TL 4.x
    bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
    bridge.enable_compatibility_mode(disable_warnings=True)
    from sae_lens import SAE
    sae = SAE.from_pretrained("gpt2-small-res-jb", "blocks.8.hook_resid_pre", device="cpu")   # v6: hanya objek SAE
    print("model + SAE dimuat", T(), "| d_in", sae.cfg.d_in, "d_sae", sae.cfg.d_sae)

    # 3) aktivasi residual lapis 8 (tersentral) dan neuron MLP lapis 7, posisi BOS dibuang
    X, N, TOK, POS = [], [], [], []
    names = ("blocks.8.hook_resid_pre", "blocks.7.mlp.hook_post")
    for si, s in enumerate(seqs):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(torch.tensor([s]), names_filter=lambda n: n in names)
        X.append(cache[names[0]][0, 1:].float()); N.append(cache[names[1]][0, 1:].float())
        TOK += s[1:]; POS += [(si, j) for j in range(1, len(s))]
    X = torch.cat(X); N = torch.cat(N); n = X.shape[0]
    print("aktivasi", tuple(X.shape), "rata-rata |mean_d(x)| (0 bila tersentral):", f"{float(X.mean(-1).abs().mean()):.3g}", T())

    cnt = torch.zeros(sae.cfg.d_sae); l0s = []; num = 0.0
    F = torch.empty(n, sae.cfg.d_sae)                    # 7.698 × 24.576 float32 ≈ 0,76 GB; diisi per blok agar puncak memori rendah
    with torch.no_grad():
        for a in range(0, n, 2048):
            xb = X[a:a + 2048]; f = sae.encode(xb); xh = sae.decode(f)
            cnt += (f > 0).sum(0); l0s.append((f > 0).sum(-1).float()); num += float(((xh - xb) ** 2).sum())
            F[a:a + 2048] = f
    l0 = torch.cat(l0s); fvu = num / float(((X - X.mean(0)) ** 2).sum())
    print(f"L0 rata-rata {float(l0.mean()):.1f} (median {float(l0.median()):.0f}); FVU {fvu:.4f}; "
          f"latent hidup (>=1 aktif) {int((cnt > 0).sum())}/{sae.cfg.d_sae}; >=3 aktif {int((cnt >= 3).sum())}", T())

    strs = [tok.decode([t]) for t in TOK]
    OFF = np.cumsum([0] + [len(x) - 1 for x in seqs]).tolist()
    WU = bridge.W_U.detach().float()                     # (768, 50257); .detach() wajib sebelum .numpy()

    def konteks(k, before=8, after=3):
        si, j = POS[k]; s = seqs[si]; lo = max(1, j - before); hi = min(len(s), j + after + 1)
        return [tok.decode([t]) for t in s[lo:hi]], j - lo, (si, lo, hi)

    def unit(col, wout, jenis, idx):
        a = col.numpy(); nz = a[a > 0]; order = np.argsort(-a)[:12]; contoh = []
        for k in order:
            if a[k] <= 0:
                break
            toks, at, (si, lo, hi) = konteks(int(k))
            acts = [round(float(a[OFF[si] + jj - 1]), 2) for jj in range(lo, hi)]
            contoh.append({"tokens": toks, "pos": at, "act": round(float(a[k]), 3), "acts": acts})
        lg = (wout @ WU).numpy(); top = np.argsort(-lg)[:8]; bot = np.argsort(lg)[:8]
        hist = np.histogram(nz, bins=12, range=(0, float(nz.max())))[0].tolist() if nz.size else []
        return {"jenis": jenis, "id": int(idx), "frek": round(float((a > 0).mean()), 5), "n_aktif": int((a > 0).sum()),
                "maks": round(float(a.max()), 3), "hist": hist, "contoh": contoh,
                "logit_naik": [[tok.decode([int(t)]), round(float(lg[t]), 3)] for t in top],
                "logit_turun": [[tok.decode([int(t)]), round(float(lg[t]), 3)] for t in bot]}

    # 4) pemilihan unit (urutan RNG sama dengan riset agar 45 latent acak dan 10 neuron identik)
    live = torch.nonzero(cnt >= 3).flatten().numpy()
    rng = np.random.default_rng(42)
    acak = rng.choice(live, size=min(45, len(live)), replace=False).tolist()
    rng_seri = np.random.default_rng(2026)               # pemecah seri terpisah (koreksi riset §4.4: seri dulu condong ke indeks besar)
    conc = []
    for i in torch.nonzero(cnt >= 8).flatten().tolist():
        col = F[:, i]; topk = torch.topk(col, 10).indices.tolist(); ts = [strs[k].strip().lower() for k in topk]
        mode = max(set(ts), key=ts.count); conc.append((ts.count(mode) / 10, float(rng_seri.random()), i, mode))
    conc.sort(reverse=True)
    bersih, dilihat = [], set()
    for c, _, i, mode in conc:
        if i in acak or mode in dilihat:
            continue
        bersih.append(i); dilihat.add(mode)
        if len(bersih) == 15:
            break
    padat = [i for i in torch.argsort(-cnt).tolist() if i not in acak and i not in bersih][:5]
    units = []
    for grp, ids_ in (("acak", acak), ("bersih", bersih), ("padat", padat)):
        for i in ids_:
            u = unit(F[:, i], sae.W_dec[i].detach().float(), "latent_sae", i)
            u["kelompok"] = grp; u["neuronpedia"] = f"https://www.neuronpedia.org/gpt2-small/8-res-jb/{i}"
            units.append(u)
    W_out7 = bridge.W_out[7].detach().float()            # (3072, 768): arah tulis tiap neuron ke residual
    for nid in rng.choice(3072, size=10, replace=False).tolist():
        u = unit(N[:, nid], W_out7[nid], "neuron_mlp7", nid); u["kelompok"] = "neuron"; units.append(u)

    meta = {"_sumber": "GPT-2 small (openai-community/gpt2, MIT) + SAE jbloom/GPT2-Small-SAEs-Reformatted blocks.8.hook_resid_pre (MIT) "
                       "via sae-lens 6.59.1 + transformer-lens 4.5.0 TransformerBridge (mode kompatibilitas)",
            "_tanggal": time.strftime("%Y-%m-%d"), "korpus_token": int(n), "korpus_urutan": len(seqs),
            "L0_rata2": round(float(l0.mean()), 2), "L0_median": float(l0.median()), "FVU": round(fvu, 4),
            "latent_hidup": int((cnt > 0).sum()), "latent_ge3": int((cnt >= 3).sum()), "d_sae": int(sae.cfg.d_sae),
            "prompts": PROMPTS, "unit": units}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("selesai:", len(units), "unit;", out_json.stat().st_size // 1024, "KB JSON", T())
    print("bersih:", bersih, "| padat:", padat)
    return meta


def kemas(meta: dict, aset: Path = ASET) -> None:
    """Gabungkan label tafsiran manusia (code/label_tafsiran.json) lalu tulis aset JS klasik (VAI.assets)."""
    label = json.loads(LABEL.read_text(encoding="utf-8")) if LABEL.exists() else {}
    kasar = re.compile(r"(?i)fuck|shit|nigg|cunt|bitch")       # token kosakata GPT-2 di daftar logit; korpus sendiri sudah dibaca manusia
    n_sensor = 0
    for u in meta["unit"]:
        key = ("latent:" if u["jenis"] == "latent_sae" else "neuron:") + str(u["id"])
        if key in label:
            u["label"], u["tafsir"] = label[key]["label"], label[key]["tafsir"]
        for kol in ("logit_naik", "logit_turun"):
            for pasangan in u[kol]:
                if kasar.search(pasangan[0]):
                    pasangan[0] = pasangan[0].strip()[:1] + "•••"; n_sensor += 1
    meta["disensor"] = n_sensor
    body = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    js = ("/* sae-fitur-publik — latent SAE GPT-2 small lapis 8 (resid_pre) + neuron MLP lapis 7, untuk lab-penjelajah-fitur (M42).\n"
          "   Dibuat oleh modules/m42-interp-fitur/code/ekstrak_fitur_sae.py; rincian sumber dan lisensi: sae-fitur-publik.NOTICE.md.\n"
          "   Label (field 'label', 'tafsir') = tafsiran manusia builder kursus, bukan fakta dan bukan label Neuronpedia. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['sae-fitur-publik'] = " + body + ";\n})();\n")
    aset.write_text(js, encoding="utf-8")
    print("aset ditulis:", aset, f"{aset.stat().st_size:,} byte;", sum(1 for u in meta["unit"] if "label" in u), "unit berlabel")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--korpus", type=Path, default=SCRATCH / "korpus_gpt2.json", help="cache korpus lanjutan GPT-2")
    ap.add_argument("--json", type=Path, default=SCRATCH / "fitur_gpt2_res8.json", help="keluaran JSON mentah")
    ap.add_argument("--kemas-saja", action="store_true", help="lewati ekstraksi; kemas ulang JSON + label menjadi aset")
    ap.add_argument("--tanpa-aset", action="store_true", help="jangan tulis assets/models/sae-fitur-publik.js")
    a = ap.parse_args()
    meta = json.loads(a.json.read_text(encoding="utf-8")) if a.kemas_saja else ekstrak(a.korpus, a.json)
    if not a.tanpa_aset:
        kemas(meta)
