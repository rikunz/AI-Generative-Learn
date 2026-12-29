# -*- coding: utf-8 -*-
"""[dijalankan] Jawaban nyata Qwen/Qwen2.5-0.5B (base) atas 3 chunk teratas sesudah rerank, di CPU (inferensi saja).

Mereproduksi sebagian jawaban_model di aset rag-praterhitung (run riset R29, 24 Des 2026): prompt one-shot yang sama,
greedy, bobot bf16 (float32 0,5B tidak muat di batas memori proses mesin kursus, R29 §15), jawaban = baris pertama.
Generasi dihentikan pada baris baru pertama: token sebelum baris baru identik dengan run tanpa penghentian (greedy),
hanya lebih cepat. Jalankan paling banyak ±5 pertanyaan per proses agar di bawah ±3 menit.

Jalankan dari folder modul (butuh code/out/rerank_cpu.json):
  ../../.work/venv/Scripts/python.exe code/generasi_cpu.py Q07 Q35 Q45
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rag import chunks_korpus  # noqa: E402

NAME = "Qwen/Qwen2.5-0.5B"


def main(qids: list[str]) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    torch.set_num_threads(4)
    S = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))
    R = json.loads((HERE / "out" / "rerank_cpu.json").read_text(encoding="utf-8"))
    CH = {c["id"]: c["text"] for c in chunks_korpus(S["korpus_arunika"]["dokumen"], 64, True)}
    QQ = {q["id"]: q for q in S["pertanyaan_uji"]["pertanyaan"]}
    order = {p["id"]: p["urutan_rerank"] for p in R["pertanyaan"]}
    tpl = S["jawaban_contoh"]["generator"]["prompt_template"]
    shot = tpl.split("[<id chunk 1>]")[0]                 # instruksi + dua contoh one-shot, persis seperti run riset
    stored = S["jawaban_contoh"]["jawaban_model"]
    t0 = time.time()
    tk = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()

    class BarisBaru(StoppingCriteria):
        def __init__(self, n0: int):
            self.n0 = n0

        def __call__(self, input_ids, scores, **kw):
            return "\n" in tk.decode(input_ids[0, self.n0:], skip_special_tokens=True)

    for qid in qids:
        top3 = order[qid][:3]
        prompt = shot + "".join(f"[{cid}] {CH[cid]}\n" for cid in top3) + f"Pertanyaan: {QQ[qid]['q']}\nJawaban:"
        enc = tk(prompt, return_tensors="pt")
        n0 = enc["input_ids"].shape[1]
        t1 = time.time()
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tk.eos_token_id,
                               stopping_criteria=StoppingCriteriaList([BarisBaru(n0)]))
        ans = tk.decode(o[0, n0:], skip_special_tokens=True).split("\n")[0].strip()
        ref = stored.get(qid, {}).get("jawaban_model")
        cocok = "" if ref is None else (" · sama dengan aset" if ref == ans else f" · BEDA dari aset: {ref!r}")
        print(f"{qid} konteks {top3} · prompt {n0} token · {time.time() - t1:.1f} dtk\n  -> {ans}{cocok}", flush=True)
    print(f"total {time.time() - t0:.1f} dtk (satu mesin, beban paralel)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["Q07", "Q35", "Q45"])
