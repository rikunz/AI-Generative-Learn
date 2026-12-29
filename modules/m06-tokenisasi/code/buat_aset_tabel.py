r"""Mengemas aset tabel-token-bahasa (lab-token-indonesia) dari sidecar riset R06.  [dijalankan]

Isi aset = angka hasil hitung riset M06 pada NTREX-128 (1.997 kalimat paralel, CC BY-SA 4.0) dan pemecahan
26 kata berimbuhan oleh 5 tokenizer. Kalimat NTREX sendiri TIDAK ikut dikemas (hanya jumlah token, kata, karakter).
Skrip ini juga menghitung ulang turunan yang dipakai lab (premium, token/kata, isi konteks setara) sebagai cek.

Jalankan dari root proyek:
  .work/venv/Scripts/python.exe -I modules/m06-tokenisasi/code/buat_aset_tabel.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # konsol Windows (cp1252) tidak bisa mencetak panah/aksara

ROOT = Path(__file__).resolve().parents[3]
SIDECAR = ROOT / "research" / "data" / "R06-tokenisasi.json"
OUT = ROOT / "assets" / "models" / "tabel-token-bahasa.js"

LANGS = ["eng", "ind", "msa", "fil", "vie", "hin", "arb", "tha", "zho", "jpn"]
TOKS = ["gpt2_r50k", "cl100k", "o200k", "qwen3.5", "gemma4", "deepseek_v4", "xlmr", "indobert"]


def main() -> None:
    d = json.loads(SIDECAR.read_text(encoding="utf-8"))
    t = d["tabel_token_bahasa"]
    m = d["morfologi_id"]
    aset = {
        "sumber": t["_sumber"], "tanggal": t["_tanggal"], "definisi": t["definisi"],
        "bahasa": LANGS, "tokenizer": TOKS,
        "korpus": {k: t["korpus"][k] for k in LANGS},
        "token": {tk: {k: t["token"][tk][k] for k in LANGS} for tk in TOKS},
        # tingkat [UNK] IndoBERT: sidecar riset (7 bahasa) + 3 bahasa yang diukur builder M06 dengan
        # code/bandingkan_tokenizer.py --tokenizer indobert (25 Des 2026; jumlah token sama persis dengan sidecar)
        "indobertUNK": dict(t["indobertUNK"], **{
            "msa": {"tokens": 53911, "unk": 16, "unk_rate": round(16 / 53911, 4), "sumber": "builder M06, 25 Des 2026"},
            "fil": {"tokens": 92292, "unk": 16, "unk_rate": round(16 / 92292, 4), "sumber": "builder M06, 25 Des 2026"},
            "jpn": {"tokens": 58315, "unk": 57044, "unk_rate": round(57044 / 58315, 4), "sumber": "builder M06, 25 Des 2026"}}),
        "morfologi": {"sumber": m["_sumber"], "tanggal": m["_tanggal"], "kata": m["kata"], "rataRata": m["rataRataToken"]},
    }
    # ---- cek turunan (vektor uji R06 §7.5) ----
    tok, kor = aset["token"], aset["korpus"]
    for tk in ("o200k", "gpt2_r50k", "qwen3.5", "gemma4"):
        r = tok[tk]["ind"] / tok[tk]["eng"]
        setara = math.floor(1_000_000 * tok[tk]["eng"] / tok[tk]["ind"])
        print(f"{tk:12s} premium ind = {tok[tk]['ind']} / {tok[tk]['eng']} = {r:.5f} | konteks 1.000.000 → setara {setara} token Inggris")
    for tk in ("gpt2_r50k", "cl100k", "o200k", "qwen3.5", "gemma4", "deepseek_v4"):
        print(f"{tk:12s} 1.000 kata Indonesia → {1000 * tok[tk]['ind'] / kor['ind']['words_ws']:.1f} token")
    print("rata-rata token per kata berimbuhan (26 kata):", {k: round(v, 2) for k, v in m["rataRataToken"].items()})

    js = ("/* tabel-token-bahasa — jumlah token NTREX-128 per bahasa × tokenizer + pemecahan 26 kata berimbuhan (riset M06).\n"
          "   Angka hasil hitung riset M06 (24 Des 2026) pada NTREX-128 (Federmann, Kocmi & Xin 2022; CC BY-SA 4.0). Kalimatnya tidak dibundel.\n"
          "   Dibuat oleh modules/m06-tokenisasi/code/buat_aset_tabel.py dari research/data/R06-tokenisasi.json. Rincian: tabel-token-bahasa.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          f"V.assets['tabel-token-bahasa'] = {json.dumps(aset, ensure_ascii=False, separators=(',', ':'))};\n"
          "})();\n")
    OUT.write_text(js, encoding="utf-8", newline="\n")
    print("ditulis", OUT.relative_to(ROOT).as_posix(), OUT.stat().st_size, "byte")


if __name__ == "__main__":
    main()
