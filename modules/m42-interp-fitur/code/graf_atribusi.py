r"""Graf atribusi mini: jaringan rancangan tangan untuk penalaran dua lompatan nama → hewan peliharaan → suara,
terinspirasi dunia Bahasa Mini v1 (FOUNDATION-SPEC §4) dan contoh Dallas → Texas → Austin (Lindsey dkk. 2025).

Tingkat verifikasi: [dijalankan] (hitungan non-neural, < 1 dtk). Sumber kebenaran angka lab-graf-atribusi (M42).
Kontribusi tepi A_{s→t} = a_s · w_{s→t} (Ameisen dkk. 2025). Karena semua simpul ReLU yang aktif bersifat linear di titik
itu, logit bisa diurai persis menjadi jumlah kontribusi JALUR (aktivasi sumber × hasil kali bobot sepanjang jalur) + bias.

    python code/graf_atribusi.py
"""
from __future__ import annotations

import sys

import numpy as np

NAMA = ["budi", "sari", "made", "ucok", "dewi", "agus"]
HEWAN = ["anjing", "kambing", "ayam", "kucing"]
SUARA = {"anjing": "menggonggong", "kambing": "mengembik", "ayam": "berkokok", "kucing": "mengeong"}
DUNIA = {"budi": "anjing", "sari": "kambing", "made": "anjing", "ucok": "ayam", "dewi": "kucing", "agus": "ayam"}
W = dict(W_NH=1.0, W_Q=1.0, W_HS=1.2, W_CS=0.8, B_S=-1.0, W_SHORT=0.3, W_SL=2.0, W_HL=0.5)


def run(prompt, ablate=None, set_=None, w=None):
    """prompt: daftar token; ablate/set_: {simpul: nilai} (nilai dipaksa sesudah dihitung)."""
    w = dict(W, **(w or {}))
    ablate, set_ = ablate or {}, set_ or {}
    a = {}

    def node(n, v):
        v = ablate.get(n, v)
        v = set_.get(n, v)
        a[n] = v
        return v

    x = {t: 1.0 for t in prompt}
    for n in NAMA:
        node(f"tok:{n}", x.get(n, 0.0))
    node("tok:suara", x.get("suara", 0.0))
    node("tok:adalah", x.get("adalah", 0.0))
    for h in HEWAN:
        node(f"hewan:{h}", max(sum(w["W_NH"] * a[f"tok:{n}"] for n in NAMA if DUNIA[n] == h), 0.0))
    node("konteks:katakan-suara", max(w["W_Q"] * a["tok:suara"], 0.0))
    node("konteks:katakan-hewan", max(w["W_Q"] * a["tok:adalah"], 0.0))
    for h in HEWAN:
        s = SUARA[h]
        pre = w["W_HS"] * a[f"hewan:{h}"] + w["W_CS"] * a["konteks:katakan-suara"] + w["B_S"] + \
            sum(w["W_SHORT"] * a[f"tok:{n}"] for n in NAMA if DUNIA[n] == h)
        node(f"katakan:{s}", max(pre, 0.0))
        node(f"katakan:{h}", max(w["W_HS"] * a[f"hewan:{h}"] + w["W_CS"] * a["konteks:katakan-hewan"] + w["B_S"], 0.0))
    logit = {}
    for h in HEWAN:
        s = SUARA[h]
        logit[s] = w["W_SL"] * a[f"katakan:{s}"] + w["W_HL"] * a[f"hewan:{h}"]
        logit[h] = w["W_SL"] * a[f"katakan:{h}"] + w["W_HL"] * a[f"hewan:{h}"]
    keys = list(logit)
    z = np.array([logit[k] for k in keys])
    p = np.exp(z - z.max())
    p /= p.sum()
    return a, logit, dict(zip(keys, p)), keys[int(np.argmax(z))]


def jalur(a, h, prompt_nama, w=None):
    """Uraian linear logit suara hewan h untuk prompt "suara hewan <nama>" (semua simpul pada jalur aktif)."""
    w = dict(W, **(w or {}))
    s, kat = SUARA[h], a[f"katakan:{SUARA[h]}"] > 0
    out = []
    if kat:
        out.append((f"{prompt_nama} → hewan:{h} → katakan:{s} → logit", a[f"tok:{prompt_nama}"] * w["W_NH"] * w["W_HS"] * w["W_SL"]))
        out.append((f"suara → konteks:katakan-suara → katakan:{s} → logit", a["tok:suara"] * w["W_Q"] * w["W_CS"] * w["W_SL"]))
        out.append((f"{prompt_nama} → katakan:{s} → logit (jalan pintas)", a[f"tok:{prompt_nama}"] * w["W_SHORT"] * w["W_SL"]))
        out.append((f"bias katakan:{s} → logit", w["B_S"] * w["W_SL"]))
    out.append((f"{prompt_nama} → hewan:{h} → logit (langsung)", a[f"tok:{prompt_nama}"] * w["W_NH"] * w["W_HL"]))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    kasus = {
        "P1 suara hewan budi": run(["suara", "budi"]),
        "P1 + ablasi hewan:anjing": run(["suara", "budi"], ablate={"hewan:anjing": 0.0}),
        "P1 + tukar anjing->kucing": run(["suara", "budi"], ablate={"hewan:anjing": 0.0}, set_={"hewan:kucing": 1.0}),
        "P1 + ablasi konteks:katakan-suara": run(["suara", "budi"], ablate={"konteks:katakan-suara": 0.0}),
        "P1 tanpa jalan pintas (W_SHORT = 0)": run(["suara", "budi"], w={"W_SHORT": 0.0}),
        "P2 hewan budi adalah": run(["budi", "adalah"]),
        "P3 suara hewan dewi": run(["suara", "dewi"]),
        "P4 suara hewan ucok": run(["suara", "ucok"]),
        "P5 suara (tanpa nama)": run(["suara"]),
    }
    for k, (a, logit, p, am) in kasus.items():
        top = sorted(p.items(), key=lambda t: -t[1])[:3]
        print(f"{k:38s} argmax {am:13s} | p: " + ", ".join(f"{n} {v:.4f}" for n, v in top) +
              " | logit teratas: " + ", ".join(f"{n} {v:.2f}" for n, v in sorted(logit.items(), key=lambda t: -t[1])[:2]))
    a, logit, p, _ = kasus["P1 suara hewan budi"]
    print("\naktivasi P1:", {k: round(v, 3) for k, v in a.items() if v})
    print("uraian jalur logit 'menggonggong' (P1):")
    tot = 0.0
    for nama, v in jalur(a, "anjing", "budi"):
        tot += v
        print(f"   {v:+.2f}  {nama}")
    print(f"   = {tot:.2f}  (logit dihitung langsung: {logit['menggonggong']:.2f})")
