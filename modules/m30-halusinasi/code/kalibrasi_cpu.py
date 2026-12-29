"""Inferensi CPU: keyakinan model kecil pada soal pilihan ganda MMLU (zero-shot) → logit 4 huruf.  [dijalankan]

Membuat ulang data aset kalibrasi-data (R30 §4.2, §5.2). Tanpa training: hanya forward pass model publik kecil.

Pemakaian (dari folder modul; potong per ≤ 3 menit karena batas proses mesin kursus):
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\kalibrasi_cpu.py --model HuggingFaceTB/SmolLM2-135M --end 30 --out smol.jsonl --cek
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\kalibrasi_cpu.py --model Qwen/Qwen2.5-0.5B --dtype bf16 --start 0 --end 5 --out qwen.jsonl --cek
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\kalibrasi_cpu.py --ringkas smol.jsonl

Untuk tiap soal hanya empat logit yang dihitung: W[" A"…" D"] @ h, dengan h = last_hidden_state posisi terakhir (sudah
melewati norm akhir). Itu menghemat perkalian d × V (896 × 151.936 pada Qwen2.5-0.5B) per soal. Keluaran JSONL per baris:
{"i": indeks sampel, "row": baris MMLU, "subject": ..., "logits": [4 angka, 4 desimal], "answer": 0-3, "ntok": panjang prompt}.
Berkas ditulis + flush per baris, jadi potongan yang dihentikan timeout tidak hilang.

Catatan mesin kursus (R30 §4.2): Qwen2.5-0.5B float32 melampaui batas memori 3 GB per proses → pakai --dtype bf16
(±3,6–12 detik per soal tergantung beban CPU). SmolLM2-135M float32 ±0,3 detik per soal.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

T_MULAI = time.time()          # batas waktu dihitung sejak proses mulai (termasuk antre slot torch dan memuat model)
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
REVISI = {"Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
          "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
          "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac"}
MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
SIDECAR_SERI = {"Qwen/Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B (base)", "HuggingFaceTB/SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M (base)",
                "HuggingFaceTB/SmolLM2-135M-Instruct": "HuggingFaceTB/SmolLM2-135M-Instruct"}


def cari_parquet(arg: str | None) -> str:
    """Berkas MMLU all/test: argumen --parquet, salinan riset, atau unduh dari Hugging Face (±3,5 MB, MIT)."""
    if arg:
        return arg
    salinan = ROOT / ".work" / "scratch" / "riset-M30" / "data" / "mmlu_test.parquet"
    if salinan.exists():
        return str(salinan)
    from huggingface_hub import hf_hub_download
    return hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset", revision=MMLU_REV)


def prompt(row) -> str:
    """Prompt zero-shot standar MMLU (sama dengan riset)."""
    s = f"The following are multiple choice questions (with answers) about {row.subject.replace('_', ' ')}.\n\n"
    s += row.question.strip() + "\n"
    for huruf, c in zip("ABCD", row.choices):
        s += f"{huruf}. {str(c).strip()}\n"
    return s + "Answer:"


def ukur(a) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    df = pd.read_parquet(cari_parquet(a.parquet))
    idx = np.sort(np.random.RandomState(a.seed).choice(len(df), size=a.n, replace=False))
    rev = REVISI.get(a.model)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=dtype).eval()
    letter_ids = []
    for huruf in "ABCD":
        ids = tok.encode(" " + huruf, add_special_tokens=False)
        assert len(ids) == 1, (huruf, ids)          # " A" harus tepat satu token
        letter_ids.append(ids[0])
    W = model.get_output_embeddings().weight[letter_ids].float()       # (4, d); lm_head tanpa bias
    print(f"model {a.model} ({a.dtype}), {len(df)} soal MMLU, sampel {a.n} (seed {a.seed}), soal {a.start}..{min(a.end, a.n) - 1}")
    t0, j = time.time(), a.start - 1
    with open(a.out, "a", encoding="utf-8") as f, torch.inference_mode():
        for j in range(a.start, min(a.end, a.n)):
            row = df.iloc[int(idx[j])]
            enc = tok(prompt(row), return_tensors="pt")
            h = model.model(input_ids=enc.input_ids).last_hidden_state[0, -1].float()   # (d,)
            logits = (W @ h).tolist()
            f.write(json.dumps({"i": j, "row": int(idx[j]), "subject": row.subject, "logits": [round(x, 4) for x in logits],
                                "answer": int(row.answer), "ntok": int(enc.input_ids.shape[1])}) + "\n")
            f.flush()
            if time.time() - T_MULAI > a.batas:
                print("berhenti karena batas waktu di soal", j)
                break
    print(f"selesai {a.start} → {j}, {time.time() - t0:.1f} detik inferensi")


def cek(a) -> None:
    """Bandingkan logit hasil run dengan sidecar riset (logit 4 desimal)."""
    sc = json.loads((ROOT / "research" / "data" / "R30-halusinasi.json").read_text(encoding="utf-8"))
    seri = {s["model"]: s for s in sc["kalibrasi_data"]["seri"]}[SIDECAR_SERI[a.model]]
    rows = [json.loads(x) for x in open(a.out, encoding="utf-8")]
    beda = [max(abs(p - q) for p, q in zip(r["logits"], seri["logits"][r["i"]])) for r in rows]
    sama_kunci = all(r["answer"] == seri["kunci"][r["i"]] and r["row"] == seri["baris_mmlu"][r["i"]] for r in rows)
    pred_sama = sum(int(max(range(4), key=lambda k: r["logits"][k]) == max(range(4), key=lambda k: seri["logits"][r["i"]][k])) for r in rows)
    print(f"cek vs sidecar: {len(rows)} soal, kunci & baris sama: {sama_kunci}, selisih logit maks {max(beda):.4f}, "
          f"prediksi sama {pred_sama}/{len(rows)}")


def ringkas(paths) -> None:
    """Ringkasan kalibrasi dari satu atau lebih berkas JSONL (memakai project/llm_mini/calibration.py)."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "project"))
    from llm_mini import calibration as cal
    for p in paths:
        rows = sorted((json.loads(x) for x in open(p, encoding="utf-8")), key=lambda r: r["i"])
        L = np.array([r["logits"] for r in rows]); y = np.array([r["answer"] for r in rows])
        s = cal.summarize(L, y)
        print(f"{p}: n {len(y)} akurasi {s['akurasi']:.4f} keyakinan {s['rata_keyakinan']:.4f} ECE {s['ece']:.4f} "
              f"NLL {s['nll']:.4f} prediksi A/B/C/D {s['sebaran_prediksi']} T* {cal.fit_temperature(L, y):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=300)
    ap.add_argument("--out", default="kalibrasi.jsonl")
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--batas", type=float, default=150.0, help="detik sejak proses mulai")
    ap.add_argument("--cek", action="store_true", help="bandingkan dengan sidecar riset sesudah run")
    ap.add_argument("--ringkas", nargs="+", default=None, help="hanya ringkas berkas JSONL yang sudah ada")
    a = ap.parse_args()
    if a.ringkas:
        ringkas(a.ringkas)
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")   # model dari cache .work/cache/hf; hapus baris ini untuk mengunduh
    ukur(a)
    if a.cek:
        cek(a)


if __name__ == "__main__":
    main()
