r"""Steering model 260K dengan selisih rata-rata aktivasi (activation addition), semantik llama2.c run.c di NumPy.

Tingkat verifikasi: [dijalankan] (inferensi CPU model publik kecil, < 30 dtk; tanpa training dan tanpa torch).
Sumber angka lab-steering (M42): vektor v = rata-rata resid_pre[l] kalimat bahagia − kalimat sedih (R42 §4.5, §7.5).

    python code/steering_cpu.py            # dari folder modules/m42-interp-fitur/
    python code/steering_cpu.py --json code/out/steering.json

Catatan konvensi: steering "lapis 3" = menambahkan α·v ke resid_pre[3] (masuk blok 3). Di LM.js titik yang sama ditulis
steer: {layer: 2, …} karena LM menambahkan vektor di akhir blok 2. Teks hasil generasi ditandai kata kuncinya.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s260k as S  # noqa: E402

A = ["Lily was very happy.", "Tom smiled and laughed.", "The girl was so happy and she smiled.",
     "They laughed and played all day.", "Ben felt happy and excited."]
B = ["Lily was very sad.", "Tom cried and cried.", "The girl was so sad and she cried.",
     "They were sad and cried all day.", "Ben felt sad and scared."]
HAPPY = ["happy", "smil", "laugh", "fun", "joy", "excited"]
SAD = ["sad", "cry", "cried", "scared", "angry", "upset"]
PROBE = "Once upon a time, there was a girl named Lily. She felt very"
PROMPT = "Once upon a time, there was a girl named Lily. One day,"
T_HAPPY, T_SA = 393, 296                                              # " happy" dan " sa" (token pertama " sad")


def mean_resid(texts, l):
    """Rata-rata resid_pre[l] atas posisi tanpa BOS per kalimat, lalu rata-rata atas kalimat."""
    return np.mean([S.forward(S.encode(t), capture=True)[1][l][1:].mean(0) for t in texts], 0)


def hitung(teks):
    t = teks.lower()
    return sum(t.count(w) for w in HAPPY), sum(t.count(w) for w in SAD)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", type=Path, default=None, help="simpan semua angka ke JSON")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    out = {}
    pid = S.encode(PROBE)
    _, res0 = S.forward(pid, capture=True)
    norma = [float(np.linalg.norm(r, axis=1).mean()) for r in res0]
    print("ids probe:", pid)
    print("norma residual rata-rata per lapis (probe, termasuk BOS):", [round(x, 3) for x in norma])
    V = {l: mean_resid(A, l) - mean_resid(B, l) for l in range(S.L + 1)}
    print("‖v‖ per lapis 0…5:", [round(float(np.linalg.norm(V[l])), 4) for l in range(S.L + 1)])
    print("v lapis 3 [:4]:", np.round(V[3][:4], 4).tolist())
    out["norma_v"] = {l: float(np.linalg.norm(V[l])) for l in V}
    out["v_L3"] = V[3].tolist()
    out["norma_residual_probe"] = norma

    def soft(lg):
        p = np.exp(lg - lg.max())
        return p / p.sum()

    lg = S.forward(pid)[-1]
    p = soft(lg)
    top = np.argsort(-p)[:5]
    print("tanpa steering top-5:", [(S.tokstr[i], round(float(p[i]), 4)) for i in top],
          "| logit(happy) − logit(sa) =", round(float(lg[T_HAPPY] - lg[T_SA]), 4))
    out["selisih"] = {}
    for l in range(1, S.L + 1):
        row = []
        for al in (-8, -4, -2, 0, 2, 4, 8, 16):
            lg = S.forward(pid, steer=(l, V[l], al))[-1]
            p = soft(lg)
            row.append([al, round(float(lg[T_HAPPY] - lg[T_SA]), 3), round(float(p[T_HAPPY]), 4), S.tokstr[int(np.argmax(lg))]])
        out["selisih"][l] = row
        print(f"lapis {l} semua posisi [α, selisih logit, P(happy), top-1]:", row)
    lg = S.forward(pid, steer=(3, V[3], 2))[-1]
    p = soft(lg)
    print("lapis 3, α = 2, top-5:", [(S.tokstr[i], round(float(p[i]), 4)) for i in np.argsort(-p)[:5]])

    P0 = len(S.encode(PROMPT))
    print(f"\ngenerasi greedy 50 token, lapis 3, steering mulai posisi {P0} (hanya teks baru):")
    out["generasi"] = {}
    for al in (-6, -2, 0, 1, 2, 3, 6):
        ids = S.greedy(PROMPT, 50, steer=(3, V[3], al, P0))
        txt = S.decode(ids)[len(PROMPT):]
        h, s = hitung(txt)
        rasio = abs(al) * float(np.linalg.norm(V[3])) / norma[3]
        out["generasi"][al] = {"teks": txt, "happy": h, "sad": s, "rasio": rasio}
        print(f"α = {al:>3}  |α|‖v‖/‖x‖ = {rasio:.2f}  happy={h} sad={s} | {txt[:150]!r}")

    print("\nsteering di SEMUA posisi (termasuk prompt), prompt 'Once upon a time', 40 token:")
    for al in (0, -4):
        ids = S.greedy("Once upon a time", 40, steer=(3, V[3], al, 0))
        print(f"α = {al:>3} | {S.decode(ids)[:110]!r}")
    print(f"\nselesai dalam {time.time() - t0:.1f} dtk")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("JSON:", a.json)


if __name__ == "__main__":
    main()
