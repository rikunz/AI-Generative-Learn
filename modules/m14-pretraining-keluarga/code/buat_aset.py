"""Kemas keluaran inferensi menjadi aset lab: assets/models/fillmask-contoh.js dan assets/models/icl-kurva.js.

[dijalankan] Tanpa torch, tanpa jaringan. Membaca code/out/fillmask.json (code/fillmask_cpu.py) dan
code/out/icl_*.json (code/icl_cpu.py), menggabungkannya, lalu menulis skrip klasik yang mengisi VAI.assets[...]
(halaman file:// tidak boleh fetch berkas lokal). Isi angka tidak diubah; hanya struktur dipadatkan.

Pemakaian (dari folder modul):  python code/buat_aset.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "out"
DEST = ROOT / "assets" / "models"


def tulis(aset_id: str, data: dict, kepala: str) -> None:
    js_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    sha = hashlib.sha256(js_json.encode("utf-8")).hexdigest()
    isi = (f"/* {aset_id} — {kepala}\n   Dibuat oleh modules/m14-pretraining-keluarga/code/buat_aset.py; rincian: {aset_id}.NOTICE.md */\n"
           "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
           f"V.assets['{aset_id}'] = {js_json};\n}})();\n")
    path = DEST / f"{aset_id}.js"
    path.write_text(isi, encoding="utf-8")
    print(f"{path.relative_to(ROOT).as_posix()}: {path.stat().st_size:,} byte, sha256 JSON {sha}")


def fillmask() -> None:
    src = json.loads((OUT / "fillmask.json").read_text(encoding="utf-8"))
    label = {"google-bert/bert-base-uncased": "BERT-base (2018)", "jhu-clsp/mmBERT-small": "mmBERT-small (2025)"}
    data = {
        "format": "fillmask-contoh-v1",
        "meta": {"tanggal": src["_tanggal"], "sumber": src["_sumber"], "versi": src["versi"],
                 "kondisi": "CPU, float32; probabilitas = softmax atas seluruh vocab di posisi mask, tanpa filter",
                 "teks": "40 kalimat ditulis sendiri untuk kursus (20 Indonesia, 20 Inggris)"},
        "kalimat": src["kalimat"],
        "model": [{**m["meta"], "label": label.get(m["meta"]["repo"], m["meta"]["repo"]),
                   "hasil": {h["id"]: {"top": [[t["teks"], t["token"], t["p"]] for t in h["top10"]],
                                        "harapan": h["harapan"], "di_top10": h["harapan_di_top10"]} for h in m["hasil"]}}
                  for m in src["model"]],
        "gpt2": {**src["pembanding_kausal"]["meta"],
                 "hasil": {h["id"]: {"kiri": h["konteks_kiri"], "top": [[t["teks"], t["token"], t["p"]] for t in h["top10"]],
                                      "harapan": h["harapan"], "di_top10": h["harapan_di_top10"]}
                           for h in src["pembanding_kausal"]["hasil"]}},
    }
    tulis("fillmask-contoh", data, "10 tebakan teratas BERT-base dan mmBERT-small untuk 40 kalimat + GPT-2 konteks kiri. "
          "Hasil inferensi CPU, bukan training.")


def icl() -> None:
    files = sorted(OUT.glob("icl_*.json"))
    model, tugas, proto, versi, tanggal = {}, {}, None, None, None
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        proto, versi, tanggal = d["protokol"], d["versi"], d["_tanggal"]
        tugas.update(d["tugas"])
        m = d["model"]
        e = model.setdefault(m["repo"], {"repo": m["repo"], "sha": m["sha"], "license": m["license"], "n_param": m["n_param"],
                                          "kurva": {}, "contoh": {}, "detik": {}})
        e["kurva"].update(m["kurva"]); e["contoh"].update(m["contoh"])
        e["detik"][f.stem.split("_", 2)[-1]] = m["detik"]
    data = {"format": "icl-kurva-v1",
            "meta": {"tanggal": tanggal, "sumber": "inferensi CPU code/icl_cpu.py; tugas buatan sendiri", "versi": versi,
                     "file": [f.name for f in files]},
            "protokol": proto, "tugas": tugas, "model": model}
    tulis("icl-kurva", data, "akurasi in-context learning per jumlah contoh k (0, 1, 2, 4, 8) untuk SmolLM2-135M dan GPT-2 "
          "pada 4 tugas buatan sendiri. Hasil inferensi CPU, bukan training.")


if __name__ == "__main__":
    fillmask()
    icl()
