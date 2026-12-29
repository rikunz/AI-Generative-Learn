"""Membuat dua aset lab M27 dari sidecar riset, lalu menurunkan ulang statistik pentingnya sebagai pemeriksaan.

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] (Python 3.12, tanpa dependensi).
Masukan : research/data/R27-prompting-konteks.json (riset R27, 24 Des 2026).
Keluaran: assets/models/posisi-konteks-data.js   -> VAI.assets['posisi-konteks-data']
          assets/models/sensitivitas-prompt.js   -> VAI.assets['sensitivitas-prompt']

posisi-konteks-data : angka tabel paper yang dikutip (Liu dkk. arXiv 2307.03172v3 Lampiran G + Tabel 1 dan 3;
                      Zhang dkk. arXiv 2605.23170v1 Tabel 1 dan 16). Tidak ada angka buatan.
sensitivitas-prompt : hasil inferensi CPU Qwen/Qwen2.5-0.5B (rev 060db64…, Apache-2.0) yang diukur agent riset di mesin
                      kursus pada 24 Des 2026 dengan code/sensitivitas_cpu.py (121 varian x 48 ulasan buatan sendiri).

Jalankan dari folder modul:  python code/buat_aset.py
"""
from __future__ import annotations

import itertools
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIDECAR = ROOT / "research" / "data" / "R27-prompting-konteks.json"
OUT = ROOT / "assets" / "models"
D = json.loads(SIDECAR.read_text(encoding="utf-8"))


def write_asset(asset_id: str, obj: dict, header: str) -> int:
    js = (f"/* {asset_id} — {header}\n   Dibuat oleh modules/m27-prompting-konteks/code/buat_aset.py dari research/data/R27-prompting-konteks.json.\n"
          f"   Rincian sumber dan lisensi: assets/models/{asset_id}.NOTICE.md. Dibaca lewat VAI.assets['{asset_id}']. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          f"V.assets['{asset_id}'] = " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    path = OUT / f"{asset_id}.js"
    path.write_text(js, encoding="utf-8")
    return path.stat().st_size


# ---------------------------------------------------------------- posisi-konteks-data
pk = D["posisi_konteks"]
posisi = {
    "id": "posisi-konteks-data", "versi": 1, "tanggal": "2026-12-24",
    "sumber": pk["_sumber"],
    "liu2023": {
        "tugas": pk["liu2023"]["tugas"],
        "kutipan": "Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang. Lost in the Middle: How Language Models Use Long "
                   "Contexts. arXiv 2307.03172v3 (TACL). Lampiran G (Tabel 5-7), Tabel 1 (closed-book, oracle), Tabel 3 (token rata-rata).",
        "indeks_posisi": pk["liu2023"]["indeks_posisi"],
        "model": pk["liu2023"]["model"],
        "gpt35_turbo_4k_20dok": pk["liu2023"]["gpt35_turbo_4k_20dok"],
        "gpt35_turbo_4k_closed_oracle": pk["liu2023"]["gpt35_turbo_4k_closed_oracle"],
    },
    "zhang2026": {
        "tugas": pk["zhang2026"]["tugas"],
        "kutipan": "Zhang, Cui, Huang, Sang. Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks. "
                   "arXiv 2605.23170v1 (Mei 2026). Tabel 1 (filler with_solutions) dan Tabel 16 (questions_only_v2).",
        "panjang": pk["zhang2026"]["panjang"],
        "with_solutions": pk["zhang2026"]["with_solutions"],
        "questions_only_v2": pk["zhang2026"]["questions_only_v2"],
        "signifikan_bonferroni": pk["zhang2026"]["signifikan_bonferroni"],
    },
}
kb1 = write_asset("posisi-konteks-data", posisi, "akurasi terhadap posisi informasi relevan (data paper yang dikutip)")

# ---------------------------------------------------------------- sensitivitas-prompt
sp = D["sensitivitas_prompt"]
KEYS = ["exp", "fmt", "demos", "instr", "prefix_tokens", "benar", "frac_pred_positif", "massa_label", "benar_per_item"]
varian = [[v[k] for k in KEYS] for v in sp["varian"]]
sens = {
    "id": "sensitivitas-prompt", "versi": 1, "tanggal": "2026-12-24",
    "model": {"nama": "Qwen/Qwen2.5-0.5B", "revisi": "060db6499f32faf8b98477b0a26969ef7d8b9987", "lisensi": "Apache-2.0",
              "jenis": "base (tanpa instruction tuning)", "presisi": "bobot bf16, hitungan fp32",
              "lingkungan": "torch 2.16.0+cpu, transformers 5.27.1, 4 thread, CPU i7-12700H"},
    "skrip": "modules/m27-prompting-konteks/code/sensitivitas_cpu.py (draf riset: .work/scratch/riset-M27/code/sensitivitas_cpu.py)",
    "skor": sp["skor"],
    "instruksi_zeroshot": sp["instruksi_zeroshot"],
    "format": sp["format"], "label": sp["label"],
    "contoh": [[c["teks"], c["label"]] for c in sp["contoh"]],
    "himpunan_contoh_A": sp["himpunan_contoh_A"],
    "uji": [[u["teks"], u["label"]] for u in sp["uji"]],
    "kunci_varian": KEYS,
    "varian": varian,
}
kb2 = write_asset("sensitivitas-prompt", sens, "sebaran akurasi few-shot terhadap urutan dan format (inferensi CPU praterhitung)")
print(f"posisi-konteks-data.js {kb1 / 1024:.1f} kB ; sensitivitas-prompt.js {kb2 / 1024:.1f} kB")

# ---------------------------------------------------------------- pemeriksaan: turunkan ulang statistik dari data mentah
R = sp["varian"]
print("jumlah varian", len(R), "| per eksperimen", {e: sum(1 for v in R if v["exp"] == e) for e in ("zeroshot", "urutan", "jumlah")})
uniq = {(v["exp"], v["fmt"], tuple(v["demos"]), v["instr"]) for v in R}
print("kunci unik", len(uniq))
for v in R:   # string benar_per_item harus konsisten dengan hitungan benar
    assert v["benar_per_item"].count("1") == v["benar"] and len(v["benar_per_item"]) == 48


def wilson(k, n=48, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * max(0, c - h), 1), round(100 * min(1, c + h), 1)


ur = [v for v in R if v["exp"] == "urutan"]
per = defaultdict(list)
for v in ur:
    per[v["fmt"]].append(v)
for f in sorted(per):
    acc = [v["benar"] for v in per[f]]
    hist = dict(sorted({k: acc.count(k) for k in set(acc)}.items()))
    print(f"{f}: n {len(acc)} min {min(acc)} median {st.median(acc)} maks {max(acc)} mean {st.mean(acc):.2f} hist {hist}")
allacc = [v["benar"] for v in ur]
print("semua 96: min", min(allacc), "median", st.median(allacc), "maks", max(allacc), "mean", round(st.mean(allacc), 2))
print("zero-shot:", {v["fmt"]: (v["benar"], v["massa_label"]) for v in R if v["exp"] == "zeroshot"})
for f in sorted(per):
    for lab in ("positif", "negatif"):
        g = [v for v in per[f] if v["label_contoh_terakhir"] == lab]
        print(f"  recency {f}|{lab}: frac_pos {st.mean(v['frac_pred_positif'] for v in g):.3f} akurasi {100 * st.mean(v['benar'] for v in g) / 48:.2f}%")
k1 = [v for v in R if v["exp"] == "jumlah" and len(v["demos"]) == 1]
for v in sorted(k1, key=lambda v: v["demos"]):
    d = v["demos"][0]
    print(f"  k=1 contoh [{d}] ({sp['contoh'][d]['label']}): benar {v['benar']}, frac_pos {v['frac_pred_positif']}")
byk = defaultdict(list)
for v in R:
    if v["exp"] == "jumlah":
        byk[len(v["demos"])].append(v["benar"])
byk[4] = [v["benar"] for v in per["F1"]]
for k_ in sorted(byk):
    xs = byk[k_]
    print(f"  k={k_}: n {len(xs)} min {min(xs)} median {st.median(xs)} maks {max(xs)} rata-rata {100 * st.mean(xs) / 48:.1f}%")
best = max(ur, key=lambda v: v["benar"])
worst = min(ur, key=lambda v: v["benar"])
b01 = sum(1 for x, y in zip(best["benar_per_item"], worst["benar_per_item"]) if x == "1" and y == "0")
b10 = sum(1 for x, y in zip(best["benar_per_item"], worst["benar_per_item"]) if x == "0" and y == "1")
p_ex = min(1.0, 2 * sum(math.comb(b01 + b10, i) for i in range(min(b01, b10) + 1)) / 2 ** (b01 + b10))
print("terbaik", best["fmt"], best["demos"], best["benar"], "| terburuk", worst["fmt"], worst["demos"], worst["benar"],
      "| McNemar b01", b01, "b10", b10, "p eksak", p_ex)
print("Wilson 95%:", {k_: wilson(k_) for k_ in (40, 42, 43, 44, 45, 46, 47, 48)})
miss = [sum(1 for v in ur if v["benar_per_item"][i] == "0") for i in range(48)]
top = sorted(range(48), key=lambda i: -miss[i])[:4]
print("item paling sering salah (dari 96):", [(sp["uji"][i]["teks"], miss[i]) for i in top])


def spearman(a, b):
    def rank(x):
        idx = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and x[idx[j + 1]] == x[idx[i]]:
                j += 1
            for q in range(i, j + 1):
                r[idx[q]] = (i + j) / 2 + 1
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return round(num / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)), 3)


perms = sorted({tuple(v["demos"]) for v in ur})
tab = {f: {tuple(v["demos"]): v["benar"] for v in per[f]} for f in per}
print("Spearman:", {f"{a}-{b}": spearman([tab[a][p] for p in perms], [tab[b][p] for p in perms]) for a, b in itertools.combinations(sorted(tab), 2)})

# ---------------------------------------------------------------- vektor uji lab 3D (interpolasi permukaan Liu dkk.)
L = posisi["liu2023"]
IDX = {int(k): v for k, v in L["indeks_posisi"].items()}


def rel(N): return [i / (N - 1) for i in IDX[N]]


def row_at(N, row, x):
    xs = rel(N)
    for j in range(len(xs) - 1):
        if xs[j] <= x <= xs[j + 1]:
            t = (x - xs[j]) / (xs[j + 1] - xs[j])
            return row[j] + t * (row[j + 1] - row[j])
    return row[-1]


def surf(model, x, tok):
    m = L["model"][model]
    vals = [row_at(N, m["akurasi"][str(N)], x) for N in (10, 20, 30)]
    lt, Ls = math.log(tok), [math.log(t) for t in m["token_rata2"]]
    if lt <= Ls[0]:
        return vals[0]
    if lt >= Ls[2]:
        return vals[2]
    j = 0 if lt <= Ls[1] else 1
    t = (lt - Ls[j]) / (Ls[j + 1] - Ls[j])
    return vals[j] + t * (vals[j + 1] - vals[j])


g = "GPT-3.5-Turbo (16K)"
print("rel 20 =", [round(v, 4) for v in rel(20)], "; rel 30 =", [round(v, 4) for v in rel(30)])
print("GPT-3.5 16K 20 dok x=0,5 ->", round(row_at(20, L["model"][g]["akurasi"]["20"], 0.5), 3))
print("GPT-3.5 16K x=0 tok 2200 ->", round(surf(g, 0.0, 2200), 3))
print("GPT-3.5 16K x=0,5 tok 3500 ->", round(surf(g, 0.5, 3500), 3))
for m in L["model"]:
    rows = [L["model"][m]["akurasi"][str(N)] for N in (10, 20, 30)]
    print(f"kedalaman U {m}: {[round(max(r[0], r[-1]) - min(r), 1) for r in rows]} ; min 30 dok {min(rows[2])} vs closed-book {L['model'][m]['closed_book']}")
Z = posisi["zhang2026"]
print("MiMo-v2-Flash tengah 64K (with_solutions) =", Z["with_solutions"]["MiMo-v2-Flash"]["akhir"][2] + Z["with_solutions"]["MiMo-v2-Flash"]["drop"][2])
print("DeepSeek-V4-Pro tengah (with_solutions) =", [a + d for a, d in zip(Z["with_solutions"]["DeepSeek-V4-Pro"]["akhir"], Z["with_solutions"]["DeepSeek-V4-Pro"]["drop"])])
print("DeepSeek-V4-Pro tengah (questions_only_v2) =", Z["questions_only_v2"]["DeepSeek-V4-Pro"]["tengah"])
drops_q = [a - t for m in Z["questions_only_v2"].values() for a, t in zip(m["akhir"], m["tengah"])]
print("questions_only_v2: penurunan tengah vs akhir", min(drops_q), "sampai", max(drops_q), "poin")
