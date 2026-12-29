"""[dijalankan] M40 · `project/llm_mini/eval.py` pada Bahasa Mini v1 (non-neural, ±1–2 detik).

Model yang dinilai: n-gram add-k (k = 0,01, V = 88) yang dilatih pada aliran `corpus(20000, 1)`, dan oracle
(distribusi eksak Bahasa Mini). Model GPT mini kursus TIDAK dilatih oleh agent (CURRICULUM §5): pembaca yang
melatihnya sendiri di M13 cukup mengganti `logprob_fn` dengan `gpt_logprob_fn(model)`.

Tiga pelajaran: (1) perplexity dan akurasi tugas tidak selalu sejalan; (2) satu detail harness (konteks yang
diberikan ke model saat menilai) mengubah perplexity; (3) 78 soal terlalu sedikit untuk membedakan 3-gram dan 4-gram.

Jalankan dari modules/m40-evaluasi/:  ../../.work/venv/Scripts/python.exe -I code/eval_bahasa_mini.py
"""
import math
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini import bahasa_mini as bm  # noqa: E402
from llm_mini.eval import (NGram, evaluate, mc_accuracy, oracle_logprob_fn, paired_diff,  # noqa: E402
                           perplexity, soal_bahasa_mini, wilson)

t0 = time.time()
train = bm.stream(bm.corpus(20000, 1))
test = [bm.encode(s) + [bm.EOS] for s in bm.corpus(2000, 2)]
ngrams = {n: NGram(n).fit(train) for n in (2, 3, 4)}
models = {f"{n}-gram": m.logprob_fn for n, m in ngrams.items()}
models["oracle"] = oracle_logprob_fn()
items = soal_bahasa_mini()
print(f"Bahasa Mini {bm.VERSION}: {len(bm.VOCAB)} token | latih {len(train)} token | uji {sum(map(len, test))} token "
      f"| lantai eksak exp(H) = {math.exp(bm.entropy_rate()['nats']):.6f} | {len(items)} soal")

print("\n== 1. perplexity: aliran (format training) vs per kalimat dengan riwayat </s>×(n−1)")
for n, m in ngrams.items():
    print(f" {n}-gram  aliran {perplexity(m.logprob_fn, test):.4f}   per kalimat {perplexity(m.logprob_fn, test, context_len=0):.4f}")
print(f" oracle  {perplexity(models['oracle'], test):.4f} (kalimat independen: konteks tidak berpengaruh)")

print("\n== 2. akurasi pilihan ganda lewat logprob (argmax Σ log p kalimat penuh)")
per = {}
kinds = [it["kategori"] for it in items]
for name, fn in models.items():
    acc, per[name] = mc_accuracy(fn, items)
    lo, hi = wilson(sum(per[name]), len(items))
    by = {k: f"{sum(c for c, kk in zip(per[name], kinds) if kk == k)}/{kinds.count(k)}" for k in dict.fromkeys(kinds)}
    print(f" {name:7s} {sum(per[name]):2d}/{len(items)} = {acc:.4f}  Wilson95 [{lo:.4f}; {hi:.4f}]  {by}")

print("\n== 3. perbandingan berpasangan pada soal yang sama")
for x, y in [("3-gram", "2-gram"), ("4-gram", "3-gram")]:
    pd = paired_diff(per[x], per[y])
    print(f" {x} vs {y}: {x}-saja {pd['b']}, {y}-saja {pd['c']}, selisih {pd['diff'] * 100:+.1f} poin, "
          f"CI95 [{pd['ci'][0] * 100:+.1f}; {pd['ci'][1] * 100:+.1f}], McNemar eksak p = {pd['p_mcnemar']:.4f}")

print("\n== 4. evaluate(): kartu hasil satu model (3-gram)")
res = evaluate(models["3-gram"], [{"nama": "ppl_uji", "jenis": "ppl", "docs": test},
                                  {"nama": "pg_78", "jenis": "mc", "items": items}], seed=1)
r = res["pg_78"]
print(f" ppl_uji {res['ppl_uji']['ppl']:.4f} ({res['ppl_uji']['n_token']} token)")
print(f" pg_78 acc {r['acc']:.4f} = {r['k']}/{r['n']} | Wilson {tuple(round(v, 4) for v in r['wilson'])} | "
      f"Wald {tuple(round(v, 4) for v in r['wald'])} | stderr {r['stderr']:.4f} | bootstrap {tuple(round(v, 4) for v in r['bootstrap'])} "
      f"| ECE {r['ece']:.4f}")
print(f"detik {time.time() - t0:.1f}")
