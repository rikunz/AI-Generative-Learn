"""Vektor acuan Python untuk tools/lib-tests/txt_check.cjs (paritas TXT.mini ↔ project/llm_mini/bahasa_mini.py).

Menulis JSON ke stdout. Dijalankan otomatis oleh txt_check.cjs dengan Python venv proyek; ±5–10 detik.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project"))

from llm_mini import bahasa_mini as bm  # noqa: E402
from llm_mini.rng import Rng  # noqa: E402


def fin(x: float):
    return x if math.isfinite(x) else None


out: dict = {}
r = Rng(42)
out["rng42"] = [r.uniform() for _ in range(5)] + [r.int(0, 9) for _ in range(5)]
out["vocab"] = bm.VOCAB_CHAT
out["world"] = bm.WORLD
out["corpus_20000_1"] = [" ".join(s) for s in bm.corpus(20000, 1)]
out["corpus_3_1"] = bm.corpus(3, 1)
out["sample_9"] = bm.sample(Rng(9))
out["stream_3_1"] = bm.stream(bm.corpus(3, 1))
out["qa_1000_7"] = bm.qa(1000, 7)
out["qa_5_22_render"] = [list(bm.render_chat(conv)) for conv in bm.qa(5, 22)]

prefixes = [[], ["budi"], ["budi", "makan"], ["kucing"], ["hewan", "budi", "adalah"], ["satu", "tambah"], ["ikan"],
            ["dia"], ["<s>", "made"], ["kucing", "besar", "itu"], ["sari", "membeli", "buku", ".", "dia"],
            ["ayam", "yang", "makan"], ["rina", "tidur", "di"], ["joko", "pergi"], ["nol", "tambah", "nol", "sama", "dengan"]]
rr = Rng(5)
for s in bm.corpus(60, 3):
    k = rr.int(0, len(s))
    prefixes.append(s[:k])
out["next_dist"] = [[p, bm.next_dist(p)] for p in prefixes]

seqs = [s + ["</s>"] for s in bm.corpus(20, 4)] + [["dia", "makan", "</s>"], ["budi", "makan", "nasi", "."],
                                                   ["hewan", "rina", "adalah", "kucing", ".", "</s>"]]
out["logprob"] = [[s, fin(bm.logprob(s))] for s in seqs]

out["entropy_rate"] = bm.entropy_rate()
lang, tplmass = bm.language()
out["language_size"] = len(lang)
out["tplmass"] = list(tplmass)
out["predicted_tokens_20000_1"] = sum(len(s) + 1 for s in bm.corpus(20000, 1))

json.dump(out, sys.stdout, ensure_ascii=False)
