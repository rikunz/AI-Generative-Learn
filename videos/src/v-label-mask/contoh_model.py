"""Jawaban nyata model mainan untuk video v-label-mask -> data.js (window.DATA). Smoke test, ±20 detik per varian di CPU.

Menjalankan project/llm_mini/sft.py persis seperti `python -m llm_mini.sft` (seed 0) untuk dua varian, lalu mencatat jawaban greedy
untuk beberapa pertanyaan uji qa(200, 99). Angkanya harus sama dengan keluaran di modul M22 (0,83/1,00 dan 0,87/0,00).

  Set-Location 'd:\\Thoriq\\Courses\\AI Generative'; & '.work\\venv\\Scripts\\python.exe' -X utf8 'videos\\src\\v-label-mask\\contoh_model.py'
"""
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AKAR / "project"))
import torch  # noqa: E402

from llm_mini import sft as S  # noqa: E402
from llm_mini.chat_template import AKHIR, VOCAB_CHAT, qa_messages, render_mini  # noqa: E402

MAKS = 16  # token yang diminta sebelum dihentikan paksa
torch.set_num_threads(min(4, torch.get_num_threads()))
uji = [c[:2] for c in qa_messages(200, 99)]
out = {"maks": MAKS, "sumber": "project/llm_mini/sft.py, seed 0; pertanyaan uji qa(200, 99)", "varian": {}}
for nama, akhir in (("asisten_saja", True), ("tanpa_akhir", False)):
    S.train_on_all, S.train_end_token = False, akhir
    r = S.run(seed=0)
    contoh = []
    for c in uji[:100]:
        prompt, _, _ = render_mini(c[:1], add_generation_prompt=True)
        mau = c[1]["content"].split()
        dapat = [VOCAB_CHAT[i] for i in S.answer(r["model"], prompt, MAKS)]
        contoh.append({"tanya": c[0]["content"], "mau": " ".join(mau), "dapat": dapat, "isi": dapat[: len(mau)] == mau, "berhenti": VOCAB_CHAT[AKHIR] in dapat})
    out["varian"][nama] = {"hist": r["hist"], "sesudah": r["after"], "berhenti": sum(q["berhenti"] for q in contoh), "isi": sum(q["isi"] for q in contoh), "contoh": contoh[:12]}
    print(nama, r["after"], r["hist"], f"| dengan {MAKS} token: isi {out['varian'][nama]['isi']}, berhenti {out['varian'][nama]['berhenti']} | {r['seconds']} dtk")
    for q in contoh[:12]:
        print("  ", q["tanya"], "=>", " ".join(q["dapat"]), "| mau:", q["mau"])
(Path(__file__).parent / "data.js").write_text("// Dibuat contoh_model.py dari model mainan M22. Jangan diedit manual.\nwindow.DATA = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
