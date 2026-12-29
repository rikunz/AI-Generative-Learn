"""masked_diffusion_mini.py — masked diffusion dengan denoiser EKSAK pada Bahasa Mini (modul M21).

[dijalankan] Python 3.12 + numpy 2.5.5, CPU, tanpa torch dan tanpa training (± 10–20 detik).

Isi:
  Canvas(L)            distribusi eksak p(x | |x| = L) + grup kalimat per himpunan posisi terbuka
  schedule(n, k)       pembagian token per langkah gaya LLaDA
  forward_mask(...)    proses maju: tiap token di-mask independen dengan peluang t
  marg(cv, rev)        denoiser eksak: marginal tiap posisi tertutup bersyarat token terbuka
  solve(cv, order, ...) P(kalimat akhir sah) dan harapan jumlah langkah, dihitung EKSAK (bukan Monte Carlo)
  denoise(...)         satu lintasan sampel (token di satu langkah diambil saling bebas dari marginal)
  total_correlation(L) Σ H(X_i) − H(X_1..X_L)
  nelbo_exact(kalimat) objektif berbobot 1/t (bentuk LLaDA/MDLM) dengan denoiser eksak

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\masked_diffusion_mini.py
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\masked_diffusion_mini.py --L 5 --k 2 --order yakin --seed 1948

Kembaran JavaScript-nya ada di labs.js (objek DM); selftest halaman memeriksa angka yang sama.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # .../modules/m21-…/code → root proyek
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import bahasa_mini as bm               # noqa: E402  (enumerator Bahasa Mini v1, Fase 0B)
from llm_mini.rng import Rng                         # noqa: E402  (mulberry32, kembar TXT.rng di browser)

VOCAB = bm.VOCAB
IDX = {w: i for i, w in enumerate(VOCAB)}
ORDERS = ("acak", "kiri-kanan", "yakin")
EPS = 1e-12


class Canvas:
    """Kanvas panjang L. groups[U] = (of, mass): of[n] = indeks grup kalimat n bila hanya posisi di bitmask U yang
    terlihat; mass[g] = peluang total grup g. State proses balik = (U, g)."""

    def __init__(self, L: int):
        lang, _ = bm.language()
        items = sorted((s, p) for s, p in lang.items() if len(s) == L)
        self.L = L
        self.sent = [s for s, _ in items]
        self.S = np.array([[IDX[w] for w in s] for s in self.sent], dtype=np.int64)
        p = np.array([p for _, p in items], dtype=np.float64)
        self.p = p / p.sum()                          # p(x | L)
        self.N = len(self.p)
        self.full = (1 << L) - 1
        self.of, self.mass = {}, {}
        for U in range(1 << L):
            cols = [i for i in range(L) if U >> i & 1]
            if cols:
                _, of = np.unique(self.S[:, cols], axis=0, return_inverse=True)
                of = of.ravel()
            else:
                of = np.zeros(self.N, dtype=np.int64)
            self.of[U] = of
            self.mass[U] = np.bincount(of, weights=self.p)

    def index(self, tokens) -> int:
        """indeks kalimat di kanvas (−1 bila bukan kalimat sah sepanjang L)"""
        try:
            return self.sent.index(tuple(tokens))
        except ValueError:
            return -1


def schedule(n: int, k: int) -> list[int]:
    """Token per langkah gaya LLaDA: ⌊n/k⌋, ditambah 1 untuk (n mod k) langkah pertama."""
    b, r = divmod(n, k)
    return [b + 1 if j < r else b for j in range(k)]


def forward_mask(tokens, t: float, rng: Rng) -> list[str]:
    """Proses maju: tiap token di-mask INDEPENDEN dengan peluang t (u_i < t). Satu u_i per posisi."""
    return ["[M]" if rng.uniform() < t else w for w in tokens]


def marg(cv: Canvas, rev: dict) -> dict:
    """Denoiser eksak. rev = {posisi: token}. Kembalikan {posisi tertutup: {token: peluang}} (kosong bila tak konsisten)."""
    m = np.ones(cv.N, dtype=bool)
    for i, w in rev.items():
        m &= cv.S[:, i] == IDX[w]
    Z = cv.p[m].sum()
    if Z == 0:
        return {}
    out = {}
    for i in range(cv.L):
        if i in rev:
            continue
        cnt = np.bincount(cv.S[m, i], weights=cv.p[m], minlength=len(VOCAB)) / Z
        out[i] = {VOCAB[j]: float(cnt[j]) for j in np.flatnonzero(cnt)}
    return out


def _stats(cv: Canvas, U: int):
    """Untuk semua grup g di U dan tiap posisi tertutup i: peluang maksimum dan entropi marginal (nat)."""
    ofU, mU = cv.of[U], cv.mass[U]
    ng = len(mU)
    out = {}
    for i in range(cv.L):
        if U >> i & 1:
            continue
        U2 = U | 1 << i
        of2, m2 = cv.of[U2], cv.mass[U2]
        _, rep = np.unique(of2, return_index=True)    # satu wakil kalimat per grup anak
        g = ofU[rep]
        pr = m2 / mU[g]                                # m_i(token | grup induk)
        mx = np.zeros(ng)
        np.maximum.at(mx, g, pr)
        H = np.zeros(ng)
        np.add.at(H, g, -pr * np.log(pr))
        out[i] = (np.minimum(mx, 1.0), np.maximum(H, 0.0))
    return out


def _children(cv: Canvas, U: int, A: tuple, sel=None):
    """Semua pasangan (grup induk g, grup anak h) bila posisi A dibuka dari U, dengan peluang Π_{i∈A} m_i(b_i | g).
    Hanya kombinasi token yang muncul bersama di kalimat sah yang dihasilkan; sisanya = kalimat tak sah."""
    UA = U | sum(1 << i for i in A)
    ofA = cv.of[UA]
    _, rep = np.unique(ofA, return_index=True)
    g = cv.of[U][rep]
    if sel is not None:
        keep = sel[g]
        rep, g = rep[keep], g[keep]
    pr = np.ones(len(rep))
    for i in A:
        U2 = U | 1 << i
        pr *= cv.mass[U2][cv.of[U2][rep]] / cv.mass[U][g]
    return g, ofA[rep], pr, UA


def solve(cv: Canvas, order: str, k: int | None = None, gamma: float | None = None):
    """P(kalimat akhir sah) dan E[jumlah langkah] secara eksak, dikerjakan dari state penuh ke state kosong.
    order: 'acak' | 'kiri-kanan' | 'yakin' (k langkah, jadwal LLaDA) atau 'eb' (sampler entropy-bound, ambang gamma).
    Lintasan yang menjadi tak sah berhenti; langkah gagal itu ikut dihitung."""
    L = cv.L
    if order == "eb":
        levels = list(range(L - 1, -1, -1))           # semua jumlah posisi terbuka mungkin
        csize = None
    else:
        sc = schedule(L, k)
        cum = list(np.cumsum([0] + sc))
        levels = cum[-2::-1]                           # hanya state di batas langkah
        csize = {cum[j]: sc[j] for j in range(k)}
    Vp = {cv.full: np.ones(len(cv.mass[cv.full]))}
    Ve = {cv.full: np.zeros(len(cv.mass[cv.full]))}
    for n in levels:
        for U in range(1 << L):
            if bin(U).count("1") != n:
                continue
            ng = len(cv.mass[U])
            vp, ve = np.zeros(ng), np.zeros(ng)
            masked = [i for i in range(L) if not U >> i & 1]
            if order in ("acak", "kiri-kanan"):
                c = csize[n]
                sets = list(combinations(masked, c)) if order == "acak" else [tuple(masked[:c])]
                w = 1.0 / len(sets)
                for A in sets:
                    g, h, pr, UA = _children(cv, U, A)
                    np.add.at(vp, g, w * pr * Vp[UA][h])
                    np.add.at(ve, g, w * pr * Ve[UA][h])
            else:
                st = _stats(cv, U)
                choice = []
                for gi in range(ng):
                    if order == "yakin":       # c posisi dengan peluang maksimum terbesar; seri → indeks kecil
                        rk = sorted(masked, key=lambda i: (-round(st[i][0][gi], 12), i))
                        choice.append(tuple(sorted(rk[: csize[n]])))
                    else:                      # EB: entropi naik; terima selama ΣH − H_terbesar ≤ γ
                        rk = sorted(masked, key=lambda i: (round(st[i][1][gi], 12), i))
                        acc, cum_h = [], 0.0
                        for i in rk:
                            if acc and cum_h > gamma + EPS:
                                break
                            cum_h += st[i][1][gi]
                            acc.append(i)
                        choice.append(tuple(sorted(acc)))
                for A in set(choice):
                    sel = np.array([c == A for c in choice])
                    g, h, pr, UA = _children(cv, U, A, sel)
                    if UA not in Vp:           # jarang: anak di luar level yang sudah dihitung
                        raise RuntimeError("urutan level salah")
                    np.add.at(vp, g, pr * Vp[UA][h])
                    np.add.at(ve, g, pr * Ve[UA][h])
            Vp[U], Ve[U] = vp, 1.0 + ve
    return float(Vp[0][0]), float(Ve[0][0])


def denoise(cv: Canvas, k: int, order: str, rng: Rng, gamma: float = 0.1):
    """Satu lintasan proses balik dari kanvas penuh [M]. Token yang dibuka di satu langkah diambil SALING BEBAS."""
    rev, steps, sc = {}, [], schedule(cv.L, k) if order != "eb" else None
    j = 0
    while len(rev) < cv.L:
        mg = marg(cv, rev)
        if not mg:
            break
        masked = sorted(mg)
        if order == "kiri-kanan":
            pick = masked[: sc[j]]
        elif order == "yakin":
            pick = sorted(sorted(masked, key=lambda i: (-max(mg[i].values()), i))[: sc[j]])
        elif order == "acak":                          # acak seragam: kocok Fisher–Yates, ambil sc[j] pertama
            pool = masked[:]
            for q in range(len(pool) - 1, 0, -1):
                r = int(rng.uniform() * (q + 1))
                pool[q], pool[r] = pool[r], pool[q]
            pick = sorted(pool[: sc[j]])
        else:
            H = {i: -sum(p * math.log(p) for p in mg[i].values() if p > 0) for i in masked}
            rk, pick, cum_h = sorted(masked, key=lambda i: (H[i], i)), [], 0.0
            for i in rk:
                if pick and cum_h > gamma + EPS:
                    break
                cum_h += H[i]
                pick.append(i)
            pick.sort()
        for i in pick:                                 # ambil saling bebas dari marginal masing-masing
            u, acc = rng.uniform(), 0.0
            for w, p in mg[i].items():
                acc += p
                if u < acc:
                    break
            rev[i] = w
        steps.append({i: rev[i] for i in pick})
        j += 1
    toks = [rev.get(i, "[M]") for i in range(cv.L)]
    return toks, steps, cv.index(toks) >= 0


def total_correlation(cv: Canvas):
    """TC = Σ_i H(X_i) − H(X_1..X_L) dalam nat (0 bila token independen bersyarat panjang)."""
    Hj = float(-(cv.p * np.log(cv.p)).sum())
    st = _stats(cv, 0)
    Hm = float(sum(st[i][1][0] for i in st))
    tc = Hm - Hj
    return Hj, Hm, (0.0 if abs(tc) < 1e-12 else tc)


def nelbo_exact(cv: Canvas, tokens):
    """Objektif berbobot 1/t untuk satu kalimat, diintegralkan eksak terhadap t:
    Σ_{M≠∅} B(|M|, L−|M|+1) Σ_{i∈M} −log p(x_i | x_{luar M}),  B(k, L−k+1) = ∫₀¹ t^{k−1}(1−t)^{L−k} dt = (k−1)!(L−k)!/L!"""
    n = cv.index(tokens)
    L = cv.L
    tot = 0.0
    for M in range(1, cv.full + 1):
        Uc = cv.full & ~M
        kM = bin(M).count("1")
        beta = math.factorial(kM - 1) * math.factorial(L - kM) / math.factorial(L)
        mU = cv.mass[Uc][cv.of[Uc][n]]
        s = 0.0
        for i in range(L):
            if M >> i & 1:
                U2 = Uc | 1 << i
                s -= math.log(cv.mass[U2][cv.of[U2][n]] / mU)
        tot += beta * s
    return tot, -math.log(cv.p[n])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=int, default=None, help="tampilkan satu lintasan sampel untuk panjang L")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--order", default="yakin", choices=ORDERS + ("eb",))
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1948)
    a = ap.parse_args()
    t0 = time.time()
    cvs = {L: Canvas(L) for L in (3, 4, 5, 6)}
    print("kalimat per panjang:", {L: cv.N for L, cv in cvs.items()})
    if a.L:
        cv = cvs[a.L]
        rng = Rng(a.seed)
        toks, steps, ok = denoise(cv, a.k, a.order, rng, a.gamma)
        print(f"lintasan L={a.L} k={a.k} urutan={a.order} seed={a.seed}:")
        for j, s in enumerate(steps):
            print(f"  langkah {j + 1}: buka {s}")
        print("  hasil:", " ".join(toks), "| sah" if ok else "| TIDAK sah")
        return
    cv5 = cvs[5]
    print("keyakinan L=5, semua tertutup:", [round(max(m.values()), 4) for _, m in sorted(marg(cv5, {}).items())])
    print("keyakinan L=5 {0: hewan}:", {i: round(max(m.values()), 4) for i, m in marg(cv5, {0: "hewan"}).items()})
    print("\nP(kalimat sah), token per langkah diambil saling bebas dari marginal eksak:")
    for L in (3, 4, 5, 6):
        for k in range(1, L + 1):
            row = {o: solve(cvs[L], o, k)[0] for o in ORDERS}
            print(f"  L={L} k={k} jadwal={schedule(L, k)}: " + "  ".join(f"{o}={v:.6f}" for o, v in row.items()))
    print("\nsampler entropy-bound (P(sah), E[langkah]):")
    for L in (3, 4, 5, 6):
        res = [(g, *solve(cvs[L], "eb", gamma=g)) for g in (0.01, 0.1, 0.5, 1.0, 2.0, 3.0)]
        print(f"  L={L}: " + "  ".join(f"γ={g}: {p:.6f}/{e:.4f}" for g, p, e in res))
    print("\ntotal correlation (nat): H gabungan, Σ H marginal, TC")
    for L in (3, 4, 5, 6):
        Hj, Hm, tc = total_correlation(cvs[L])
        print(f"  L={L}: {Hj:.4f}  {Hm:.4f}  {tc:.4f}")
    print("\nNELBO eksak (bobot 1/t) vs −log p(x|L):")
    for s in ("hewan budi adalah anjing .", "budi tidur di pasar .", "kucing besar itu tidur .", "budi makan nasi ."):
        toks = s.split()
        ne, nll = nelbo_exact(cvs[len(toks)], toks)
        print(f"  {s:28s} L={len(toks)}  NELBO={ne:.6f}  NLL={nll:.6f}  selisih={abs(ne - nll):.1e}")
    rng = Rng(7)
    print("\nproses maju, 'hewan budi adalah anjing .' dengan t = 0,5 (Rng(7)):",
          " ".join(forward_mask("hewan budi adalah anjing .".split(), 0.5, rng)))
    print(f"\nwaktu total: {time.time() - t0:.1f} detik")


if __name__ == "__main__":
    main()
