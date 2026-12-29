"""Uji ketahanan tata letak: panjang tiap kalimat dan letak katanya diacak, seperti suara yang sebenarnya, lalu disapu dengan sapu.mjs.

  python -X utf8 tools/video/goyang.py <id> [...] [--seed 1,2] [--langkah 0.3] [--tetap]

Suara asli tidak pernah persis sepanjang perkiraan suara.py, jadi label yang pas di pratinjau bisa bertumpuk di video jadinya. Yang dicetak hanya
tumpukan atau tepi yang bertahan >= 0,6 detik; pergantian adegan yang sekejap dilewati. --tetap: waktu yang ada sekarang saja, tanpa diacak
(dipakai sesudah dialog.js berisi waktu suara asli). dialog.js dikembalikan persis seperti semula, kecuali bila sementara itu diganti program lain.
"""
import json
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

A = Path(__file__).resolve().parents[2]


def acak(D0, seed):
    r, D, geser = random.Random(seed), json.loads(json.dumps(D0)), 0.0
    for q0, q in zip(D0["kalimat"], D["kalimat"]):
        lama, k = q0["akhir"] - q0["mulai"], r.uniform(0.88, 1.13)
        q["mulai"] = round(q0["mulai"] + geser, 3)
        q["akhir"] = round(q["mulai"] + lama * k, 3)
        n = len(q0["kata"])
        u = [min(0.97, max(0.0, (w - q0["mulai"]) / lama + (r.uniform(-0.03, 0.03) if 0 < i < n else 0))) for i, w in enumerate(q0["kata"])]
        q["kata"] = [round(q["mulai"] + x * lama * k, 3) for x in sorted(u)]
        geser += lama * (k - 1)
        for c in D["putar"]:  # contoh suara: panjangnya tetap, hanya bergeser bersama kalimat sebelumnya
            if q0["akhir"] <= D0["putar"][D["putar"].index(c)]["mulai"]:
                c["geser"] = geser
    for c in D["putar"]:
        g = c.pop("geser", 0)
        c["mulai"], c["akhir"] = round(c["mulai"] + g, 3), round(c["akhir"] + g, 3)
    D["durasi"] = round(D0["durasi"] + geser, 1)
    return D


def sapu(v, langkah):
    t = subprocess.run(["node", str(A / "tools/video/sapu.mjs"), v, str(langkah)], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=A)
    if t.returncode:
        return ["GAGAL " + (t.stderr or t.stdout).strip()[-300:]]
    out = []
    for b in t.stdout.splitlines():
        m = re.match(r"\s*([\d.]+)-([\d.]+) s \((\d+)x\)", b)
        if m and int(m[3]) * langkah >= 0.6 and float(m[2]) - float(m[1]) >= 0.5:
            out.append(b.strip())
    return out


def uji(v, seeds, langkah):
    f = A / "videos" / "src" / v / "dialog.js"
    asli = f.read_bytes()
    awal, isi = asli.decode("utf-8").split("window.DIALOG = ", 1)
    D0, out = json.loads(isi.strip().rstrip(";")), []
    if not seeds:
        return v, [("tetap", D0["durasi"], sapu(v, langkah))]
    tulisan = asli
    try:
        for s in seeds:
            if f.read_bytes() != tulisan:
                return v, out + [(s, 0, ["BERHENTI: dialog.js diganti program lain; berkas itu dibiarkan"])]
            D = acak(D0, s)
            tulisan = (awal + "window.DIALOG = " + json.dumps(D, ensure_ascii=False) + ";\n").encode("utf-8")
            f.write_bytes(tulisan)
            out.append((s, D["durasi"], sapu(v, langkah)))
    finally:
        if f.read_bytes() == tulisan:
            f.write_bytes(asli)
    return v, out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    ambil = lambda n, d: a.pop(a.index(n) + 1) if n in a else d
    seeds, langkah = [int(x) for x in ambil("--seed", "1,2").split(",")], float(ambil("--langkah", "0.3"))
    if "--tetap" in a:
        seeds = []
    ids = [x for x in a if not x.startswith("--")]
    if not ids:
        sys.exit(__doc__)
    with ThreadPoolExecutor(2) as ex:  # dua sekaligus: RAM laptop sedikit
        for v, H in ex.map(lambda v: uji(v, seeds, langkah), ids):
            n = sum(len(t) for *_, t in H)
            print(f"{v}: {'bersih' if not n else f'{n} temuan'} ({', '.join(f'{s}: {d} s' for s, d, _ in H)})", flush=True)
            for s, _, T in H:
                for t in T:
                    print(f"   [{s}] {t[:170]}", flush=True)
