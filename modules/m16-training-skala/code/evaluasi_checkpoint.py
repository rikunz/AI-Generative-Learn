r"""Menonton model belajar: inferensi CPU atas 12 checkpoint training publik EleutherAI/pythia-14m
→ aset assets/models/checkpoint-training.js (dipakai lab-menonton-belajar M16 dan lab-induction M41).

Per checkpoint dihitung:
  - loss (nat/token) pada teks Inggris tetap 226 token yang ditulis sendiri, dan pada token yang sama dengan urutan
    diacak (token pertama tetap) → selisihnya = informasi yang datang dari URUTAN, bukan dari frekuensi kata;
  - loss per token teks (untuk mewarnai token di lab) dan entropi prediksi rata-rata;
  - uji induksi: BOS + 50 token acak (ID 1000–19999, seed 1948) diulang dua kali → loss ulangan 1 vs 2, loss per
    posisi, dan skor tiap head: induksi = perhatian dari posisi i di ulangan kedua ke token SESUDAH kemunculan
    pertamanya (i − 49); previous-token = perhatian ke posisi i − 1;
  - teks greedy 16 token dan top-5 token berikutnya untuk tiga prompt.

Tingkat verifikasi: [dijalankan] — inferensi CPU, bukan training. Unduhan 12 × 28.143.920 byte (sekali, cache HF
proyek); dengan cache cukup HF_HUB_OFFLINE=1. Model wajib dimuat float32 (lihat bagian jebakan di akhir).
Jalankan dari folder modul (cmd):
    set HF_HUB_OFFLINE=1
    ..\..\.work\venv\Scripts\python.exe code\evaluasi_checkpoint.py
"""
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, GPTNeoXForCausalLM

torch.set_num_threads(4)
REPO = "EleutherAI/pythia-14m"
STEPS = [0, 16, 64, 128, 256, 512, 1000, 2000, 4000, 10000, 33000, 143000]
TOKEN_PER_LANGKAH = 1024 * 2048                         # batch Pythia: 1.024 sekuens × 2.048 token (arXiv 2304.01373)
TEKS = ("Once upon a time, there was a little girl who lived in a small house near the river. Every morning she walked to the "
        "market with her mother to buy bread, milk, and fresh fruit. The market was always busy and loud. People sold apples, "
        "oranges, fish, and flowers. One day, the girl saw an old man sitting alone under a tree. He looked tired and hungry, so "
        "she gave him half of her bread. The old man smiled and thanked her. He told her that he had been a sailor for many years "
        "and had seen the whole world. He talked about tall mountains, cold seas, and cities full of lights. The girl listened "
        "carefully and asked many questions. When the sun began to set, her mother called her name, and the girl said goodbye. "
        "The next morning, she went back to the tree, but the old man was gone. On the ground she found a small wooden boat with "
        "her name written on it. She kept the boat on her table for the rest of her life, and whenever she looked at it, she "
        "remembered the sailor and his stories about the world.")
PROMPTS = ["Once upon a time, there was a", "The capital of France is", "1, 2, 3, 4, 5,"]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

tok = AutoTokenizer.from_pretrained(REPO)               # tokenizer dari cabang main (checkpoint stepN tidak memuatnya)
ids = tok(TEKS, return_tensors="pt").input_ids          # (1, T)
T = ids.shape[1]
g = torch.Generator().manual_seed(1948)
perm = torch.randperm(T - 1, generator=g) + 1           # token pertama tetap, sisanya diacak
ids_acak = torch.cat([ids[:, :1], ids[:, perm]], dim=1)
L = 50
rnd = torch.randint(1000, 20000, (1, L), generator=g)
bos = torch.tensor([[tok.bos_token_id if tok.bos_token_id is not None else 0]])
ids_ind = torch.cat([bos, rnd, rnd], dim=1)             # (1, 101)


def nll(model, x):
    """Loss per posisi (nat) untuk memprediksi x[1:] dari x[:-1], plus logit."""
    with torch.no_grad():
        logits = model(x).logits[0].float()
    lp = F.log_softmax(logits[:-1], -1)
    return -lp.gather(1, x[0, 1:, None])[:, 0], logits


def revisi(step):
    """Hash commit cabang stepN di cache HF lokal (untuk NOTICE)."""
    p = os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--EleutherAI--pythia-14m", "refs", f"step{step}")
    return open(p).read().strip() if os.path.exists(p) else None


rows, t_all = [], time.time()
for s in STEPS:
    t0 = time.time()
    model = GPTNeoXForCausalLM.from_pretrained(REPO, revision=f"step{s}", attn_implementation="eager",
                                               dtype=torch.float32).eval()   # eager: agar attentions terisi
    l_teks, logits = nll(model, ids)
    l_acak, _ = nll(model, ids_acak)
    p = F.softmax(logits[:-1], -1)
    ent = -(p * torch.log(p + 1e-30)).sum(-1).mean().item()
    with torch.no_grad():
        o = model(ids_ind, output_attentions=True)
    lp = F.log_softmax(o.logits[0, :-1].float(), -1)
    li = -lp.gather(1, ids_ind[0, 1:, None])[:, 0]      # li[j] = loss memprediksi token posisi j+1
    l1, l2 = li[1:L].mean().item(), li[L:2 * L].mean().item()
    ind, prev = {}, {}
    q = torch.arange(L + 1, 2 * L + 1)                    # posisi di ulangan kedua
    for layer, att in enumerate(o.attentions):            # att: (1, H, S, S)
        a = att[0]
        ind_sc = a[:, q, q - L + 1].mean(-1)              # ke token SESUDAH kemunculan pertama
        prev_sc = a[:, torch.arange(2, 2 * L + 1), torch.arange(1, 2 * L)].mean(-1)
        for h in range(a.shape[0]):
            ind[f"{layer}.{h}"] = round(ind_sc[h].item(), 4)
            prev[f"{layer}.{h}"] = round(prev_sc[h].item(), 4)
    bi, bp = max(ind, key=ind.get), max(prev, key=prev.get)
    gens, top5 = {}, {}
    for pr in PROMPTS:
        x = tok(pr, return_tensors="pt").input_ids
        with torch.no_grad():
            y = model.generate(x, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
            lg = model(x).logits[0, -1].float()
        gens[pr] = tok.decode(y[0, x.shape[1]:])
        v, i = F.softmax(lg, -1).topk(5)
        top5[pr] = [[tok.decode([int(j)]), round(float(w), 4)] for w, j in zip(v, i)]
    r = dict(step=s, token_dilihat=s * TOKEN_PER_LANGKAH, loss_teks=round(l_teks.mean().item(), 4),
             loss_acak=round(l_acak.mean().item(), 4), selisih_urutan=round(l_acak.mean().item() - l_teks.mean().item(), 4),
             loss_16_awal=round(l_teks[:16].mean().item(), 4), loss_100_akhir=round(l_teks[-100:].mean().item(), 4),
             entropi_prediksi=round(ent, 4), induksi_loss_ulangan1=round(l1, 4), induksi_loss_ulangan2=round(l2, 4),
             skor_induksi_maks=[bi, ind[bi]], skor_prev_token_maks=[bp, prev[bp]],
             skor_induksi_per_head=ind, skor_prev_per_head=prev, greedy=gens, top5=top5,
             loss_per_token=[round(v, 2) for v in l_teks.tolist()],
             loss_induksi_per_posisi=[round(v, 2) for v in li.tolist()], revisi=revisi(s))
    rows.append(r)
    print(f"step {s:>6d} ({time.time() - t0:4.1f} s): teks {r['loss_teks']:.4f} acak {r['loss_acak']:.4f} "
          f"selisih {r['selisih_urutan']:+.4f} | ulangan1 {l1:.4f} ulangan2 {l2:.4f} | induksi {bi}={ind[bi]:.4f} "
          f"(3.3={ind['3.3']:.4f}) prev {bp}={prev[bp]:.4f} (2.2={prev['2.2']:.4f}) | entropi {ent:.3f} | "
          f"greedy {json.dumps(gens[PROMPTS[0]][:48], ensure_ascii=False)}")

meta = dict(model=REPO, lisensi="Apache-2.0", dibuat="2026-12-25", skrip="modules/m16-training-skala/code/evaluasi_checkpoint.py",
            pustaka=f"torch {torch.__version__}, transformers {transformers.__version__}, float32, attn_implementation='eager', CPU",
            token_per_langkah=TOKEN_PER_LANGKAH, T_teks=T, T_induksi=int(ids_ind.shape[1]), panjang_ulangan=L,
            vocab_model=model.config.vocab_size, vocab_tokenizer=len(tok), lnV=math.log(model.config.vocab_size),
            n_param=sum(p.numel() for p in model.parameters()),
            config={k: getattr(model.config, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                                          "intermediate_size", "vocab_size", "max_position_embeddings")})
aset = dict(format="checkpoint-training-v1", meta=meta, teks=TEKS, prompts=PROMPTS,
            tokens=[tok.decode([int(i)]) for i in ids[0]], checkpoints=rows)
print("META", json.dumps(meta, ensure_ascii=False))

# ---- jebakan dtype: tanpa argumen dtype, transformers 5 memuat dtype tersimpan (fp16) -----------------------
for impl in ("eager", "sdpa"):
    m16 = GPTNeoXForCausalLM.from_pretrained(REPO, revision="step143000", attn_implementation=impl).eval()
    l16, _ = nll(m16, ids)
    print(f"JEBAKAN dtype tersimpan = {m16.dtype}, attention {impl}: loss teks step143000 = {l16.mean().item():.4f} "
          f"(float32: {rows[-1]['loss_teks']:.4f})")

# ---- tulis aset (skrip klasik, bisa dimuat dari file://) ------------------------------------------------------
os.makedirs(os.path.join(os.path.dirname(__file__), "out"), exist_ok=True)
js_body = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
with open(os.path.join(os.path.dirname(__file__), "out", "checkpoint-training.json"), "w", encoding="utf-8") as f:
    json.dump(aset, f, ensure_ascii=False, indent=1)
kepala = ("/* checkpoint-training — metrik per checkpoint training publik EleutherAI/pythia-14m (Apache-2.0): loss teks tetap\n"
          "   vs teks diacak, loss per token, uji induksi (loss ulangan 1/2, skor induction & previous-token 24 head), greedy\n"
          "   dan top-5. Hasil inferensi CPU float32, bukan training. Rincian: checkpoint-training.NOTICE.md.\n"
          "   Dibuat oleh modules/m16-training-skala/code/evaluasi_checkpoint.py; dipakai M16 (dan M41). */\n")
path = os.path.join(ROOT, "assets", "models", "checkpoint-training.js")
with open(path, "w", encoding="utf-8") as f:
    f.write(kepala + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
            "V.assets['checkpoint-training'] = " + js_body + ";\n})();\n")
print(f"aset ditulis: {path} ({os.path.getsize(path):,d} byte) | total {time.time() - t_all:.1f} s")
