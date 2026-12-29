# -*- coding: utf-8 -*-
"""[dijalankan] Prompt bersumber + cek dukungan dengan project/llm_mini/rag.py (cuplikan halaman M29, < 1 detik).

Jalankan dari folder modul:  ../../.work/venv/Scripts/python.exe code/contoh_prompt.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import rag  # noqa: E402

S = json.load(open(ROOT / "research" / "data" / "R29-rag.json", encoding="utf-8"))
ch = {c["id"]: c for c in rag.chunks_korpus(S["korpus_arunika"]["dokumen"])}
print(rag.susun_prompt("Berapa denda keterlambatan per buku per hari saat ini?", [ch["D09-00"], ch["D03-02"]]))
CH = {k: v["text"] for k, v in ch.items()}
jawaban = ("Sejak 1 Desember 2026, denda keterlambatan adalah Rp500 per buku per hari [D09-00]. "
           "Denda dapat dihapus bila anggota menyumbangkan satu buku baru [D07-01].")
for r in rag.cek_dukungan(jawaban, CH, konteks=["D09-00", "D03-02"]):
    print(r["label"], r["recall_konten"], r["chunk"], "di_konteks =", r["di_konteks"])
