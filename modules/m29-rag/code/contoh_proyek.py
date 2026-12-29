# -*- coding: utf-8 -*-
"""[dijalankan] Generator tiruan + cek dukungan dengan project/llm_mini/rag.py (cuplikan halaman M29, < 1 detik).

Konteks = 3 chunk teratas sesudah rerank (aset rag-praterhitung). Jalankan dari folder modul:
  ../../.work/venv/Scripts/python.exe code/contoh_proyek.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import rag  # noqa: E402

S = json.load(open(ROOT / "research" / "data" / "R29-rag.json", encoding="utf-8"))
ch = {c["id"]: c for c in rag.chunks_korpus(S["korpus_arunika"]["dokumen"])}
Q = {q["id"]: q["q"] for q in S["pertanyaan_uji"]["pertanyaan"]}
top3 = {"Q25": ["D04-03", "D04-00", "D04-04"],
        "Q46": ["D01-00", "D04-03", "D02-01"],
        "Q49": ["D05-04", "D05-05", "D02-02"]}
for qid, ids in top3.items():
    kon = [ch[i] for i in ids]
    jawab = rag.generator_tiruan(Q[qid], kon)
    cek = rag.cek_dukungan(jawab, {c["id"]: c["text"] for c in kon})
    print(qid, "->", jawab, "|", cek[0]["label"])
