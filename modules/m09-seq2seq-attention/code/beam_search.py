"""Greedy, beam search, dan pencarian menyeluruh pada model mainan tiga langkah [dijalankan].

Python murni, < 1 detik. Angka di s-beam-search, Gambar 9.5, dan vektor uji lab-beam-search-3d
berasal dari skrip ini.

Konvensi (sama dengan lab):
- |Y| = jumlah token termasuk </s>; panjang maksimum 3 token termasuk </s>.
- Hipotesis aktif diurutkan menurut log-prob MENTAH; B teratas disimpan.
- Hipotesis yang berakhir </s> keluar dari beam (beam menyusut) dan masuk daftar selesai.
- Pemenang = skor TERNORMALISASI tertinggi di daftar selesai.

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\beam_search.py
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\beam_search.py --latihan 0.15   # Latihan 9.2
"""
import math
import sys

EOS = "</s>"
MAXLEN = 3


def model_mainan(p_eos_awal=0.25):
    """P(token | prefiks). p_eos_awal mengubah P(</s> | <s>); P(a) dan P(b) diskalakan proporsional."""
    k = (1 - p_eos_awal) / 0.75
    return {
        (): {"a": round(0.45 * k, 10), "b": round(0.30 * k, 10), EOS: p_eos_awal},
        ("a",): {"a": 0.35, "b": 0.25, EOS: 0.40},
        ("b",): {"a": 0.80, "b": 0.10, EOS: 0.10},
        ("a", "a"): {"a": 0.25, "b": 0.25, EOS: 0.50},
        ("a", "b"): {"a": 0.20, "b": 0.20, EOS: 0.60},
        ("b", "a"): {"a": 0.05, "b": 0.05, EOS: 0.90},
        ("b", "b"): {"a": 0.25, "b": 0.25, EOS: 0.50},
    }


P = model_mainan()


def lp_gnmt(n, alpha):
    """Normalisasi panjang GNMT (Wu dkk. 2016, pers. 14): ((5 + |Y|) / 6)^alpha."""
    return ((5 + n) / 6) ** alpha


def lp_pow(n, alpha):
    """Pembagi sederhana |Y|^alpha."""
    return n ** alpha


def score(logp, n, alpha, kind):
    if alpha == 0:
        return logp
    return logp / (lp_gnmt(n, alpha) if kind == "gnmt" else lp_pow(n, alpha))


def exhaustive(alpha=0.0, kind="gnmt", P=P):
    """Telusuri SEMUA kalimat sah (daun pohon), urutkan menurut skor ternormalisasi."""
    hasil = []

    def rec(prefix, logp):
        for tok, p in P[tuple(prefix)].items():
            seq, lq = prefix + [tok], logp + math.log(p)
            if tok == EOS:
                hasil.append((score(lq, len(seq), alpha, kind), lq, seq))
            elif len(seq) < MAXLEN:
                rec(seq, lq)

    rec([], 0.0)
    return sorted(hasil, key=lambda t: -t[0])


def beam(B, alpha=0.0, kind="gnmt", trace=False, P=P):
    active, finished = [([], 0.0)], []
    for step in range(1, MAXLEN + 1):
        cand = []
        for prefix, logp in active:
            for tok, p in P[tuple(prefix)].items():
                seq = prefix + [tok]
                if tok != EOS and len(seq) >= MAXLEN:   # tidak boleh melewati panjang maksimum
                    continue
                cand.append((seq, logp + math.log(p)))
        cand.sort(key=lambda t: -t[1])
        top = cand[:B]                                   # B kandidat terbaik menurut log-prob mentah
        active = []
        for seq, lq in top:
            if seq[-1] == EOS:
                finished.append((score(lq, len(seq), alpha, kind), lq, seq))
            else:
                active.append((seq, lq))
        if trace:
            print(f"  langkah {step}: kandidat =", [(" ".join(s), round(math.exp(l), 4)) for s, l in cand],
                  "\n             simpan  =", [(" ".join(s), round(math.exp(l), 4)) for s, l in top])
        if not active:
            break
    return sorted(finished, key=lambda t: -t[0])


def teks(seq):
    return " ".join(seq)


if __name__ == "__main__":
    if "--latihan" in sys.argv:
        p = float(sys.argv[sys.argv.index("--latihan") + 1])
        Q = model_mainan(p)
        print(f"Latihan 9.2: P(</s>|<s>) = {p}, P(a|<s>) = {Q[()]['a']:.4f}, P(b|<s>) = {Q[()]['b']:.4f}")
        for B in (1, 2, 3):
            f = beam(B, P=Q)
            print(f"  B={B}: {teks(f[0][2])}  P={math.exp(f[0][1]):.4f}")
        ex = exhaustive(P=Q)
        print(f"  menyeluruh: {teks(ex[0][2])}  P={math.exp(ex[0][1]):.4f}")
        print("  ambang p (keluaran kosong menang): 0.288/1.288 =", round(0.288 / 1.288, 4))
        sys.exit(0)

    print("Tujuh kalimat lengkap (tanpa normalisasi):")
    for sc, lq, seq in exhaustive():
        print(f"  {teks(seq):10s} P={math.exp(lq):.5f}  logP={lq:.4f}")
    for B in (1, 2, 3):
        print(f"\nBeam B={B} (tanpa normalisasi):")
        f = beam(B, trace=True)
        print("  selesai:", [(teks(s), round(math.exp(l), 4)) for _, l, s in f], "-> pilih", teks(f[0][2]))
    print("\nTabel vektor uji lab (pemenang dan skor):")
    for alpha, kind, nama in [(0.0, "gnmt", "tanpa"), (1.0, "pow", "|Y|^1"), (0.6, "gnmt", "GNMT 0.6"),
                              (0.2, "gnmt", "GNMT 0.2"), (1.0, "gnmt", "GNMT 1.0")]:
        sel = []
        for B in (1, 2, 3):
            f = beam(B, alpha, kind)
            sel.append(f"B={B} {teks(f[0][2])} ({f[0][0]:.4f})")
        ex = exhaustive(alpha, kind)
        print(f"  {nama:9s}: " + " | ".join(sel) + f" | menyeluruh {teks(ex[0][2])}")
    print("\nlp GNMT alpha=0.6: lp(1) =", round(lp_gnmt(1, 0.6), 4), "lp(3) =", round(lp_gnmt(3, 0.6), 4),
          "lp(10) =", round(lp_gnmt(10, 0.6), 4), "lp(20) =", round(lp_gnmt(20, 0.6), 4))
    thr = math.log(math.log(0.216) / math.log(0.25)) / math.log(8 / 6)
    print("ambang alpha GNMT (b a </s> mengalahkan </s>):", round(thr, 4))
    print("ruang pencarian V^T untuk V = 30.000, T = 20:", f"{30000 ** 20:.3e}")
