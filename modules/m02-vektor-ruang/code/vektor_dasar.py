"""M02 · vektor_dasar.py — semua contoh angka modul "Matematika Vektor".

Tingkat verifikasi: [dijalankan] penuh di CPU (±20 detik di mesin pembuat kursus).
Jalankan dari folder modul:

    ..\\..\\.work\\venv\\Scripts\\python.exe code\\vektor_dasar.py
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\vektor_dasar.py --cepat    # tanpa simulasi d = 4096 dan JL

Isi:
  1. vektor, norma, normalisasi               (s-vektor)
  2. dot product, hukum cosinus, proyeksi     (s-dot-cosine, lab-vektor-3d)
  3. tiga ukuran kemiripan                    (lab-dot-cosine)
  4. matriks sebagai transformasi             (s-matriks, lab-matriks-transformasi)
  5. SVD dan aproksimasi rank-k               (s-svd, lab-svd-lowrank)
  6. geometri dimensi tinggi                  (s-dimensi-tinggi, lab-dimensi-tinggi)
Semua angka dibandingkan dengan catatan riset research/R02-vektor-ruang.md §2 dan §7.
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np
import torch

torch.set_num_threads(4)
AKAR = pathlib.Path(__file__).resolve().parents[3]      # root proyek
sys.path.insert(0, str(AKAR / "project"))
from llm_mini.rng import Rng  # noqa: E402  (RNG yang sama dengan IMG.rng / VEC.rng di browser)


# ---------------------------------------------------------------- 1. vektor
def norma(v, p=2):
    """Norma Lp; p = 'inf' untuk norma maksimum."""
    v = np.asarray(v, dtype=np.float64)
    if p == "inf":
        return float(np.abs(v).max())
    return float((np.abs(v) ** p).sum() ** (1.0 / p))


def normalisasi(v):
    v = np.asarray(v, dtype=np.float64)
    n = norma(v)
    if n == 0:
        raise ValueError("vektor nol tidak punya arah")
    return v / n


# ---------------------------------------------------------------- 2. dot, cosine, proyeksi
def cos_sim(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (norma(a) * norma(b)))


def proyeksi(a, b):
    """proj_b(a) dan sisa yang tegak lurus b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (a @ b) / (b @ b)
    proj = t * b
    return proj, a - proj


def cek_hukum_cosinus(a, b):
    """Ruas kiri ||a-b||^2 dan ruas kanan ||a||^2 + ||b||^2 - 2|a||b|cos(theta)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    kiri = float(((a - b) ** 2).sum())
    theta = math.acos(max(-1.0, min(1.0, cos_sim(a, b))))
    kanan = norma(a) ** 2 + norma(b) ** 2 - 2 * norma(a) * norma(b) * math.cos(theta)
    return kiri, kanan


# ---------------------------------------------------------------- 3. tiga ukuran kemiripan
Q = np.array([3.0, 1.0])
KANDIDAT = {"A": (1.5, 0.5), "B": (6, 2.5), "C": (2.8, 1.4), "D": (4, 4),
            "E": (-1, 3), "F": (0.5, -0.5), "G": (-3, -1), "H": (1, 2.5)}


def peringkat(q, kandidat: dict, skala_A=1.0, normalisasi_semua=False) -> dict:
    """Peringkat menurut dot (menurun), cosine (menurun), jarak Euclidean (menaik); seri dipecah menurut id."""
    q = np.asarray(q, float)
    baris = {}
    for k, c in kandidat.items():
        c = np.asarray(c, float) * (skala_A if k == "A" else 1.0)
        qq = q
        if normalisasi_semua:
            qq, c = normalisasi(q), normalisasi(c)
        baris[k] = dict(dot=float(qq @ c), cos=cos_sim(qq, c), euclid=float(np.sqrt(((qq - c) ** 2).sum())))
    urut = lambda kunci, tanda: [k for k, _ in sorted(baris.items(), key=lambda kv: (tanda * kv[1][kunci], kv[0]))]
    return dict(nilai=baris, dot=urut("dot", -1), cos=urut("cos", -1), euclid=urut("euclid", +1))


# ---------------------------------------------------------------- 4. matriks
def preset_matriks() -> dict:
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    satu = np.ones((3, 1))
    return {
        "identitas": np.eye(3),
        "rotasi z 45°": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
        "rotasi z 90°": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float),
        "skala (2; 0,5; 1)": np.diag([2, 0.5, 1]),
        "skala (2; 2; 2)": np.diag([2.0, 2, 2]),
        "geser xy": np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], float),
        "proyeksi xy": np.diag([1.0, 1, 0]),
        "proyeksi bidang x+y+z=0": np.eye(3) - satu @ satu.T / 3,
        "refleksi z": np.diag([1.0, 1, -1]),
        "rank-1 ke garis": satu @ satu.T / 3,
    }


def det_rank(M, tol=1e-9):
    s = torch.linalg.svdvals(torch.tensor(M, dtype=torch.float64))
    rank = int((s > tol * s[0]).sum()) if s[0] > 0 else 0
    d = float(np.linalg.det(M))
    return (0.0 if abs(d) < 1e-12 else d), rank


# ---------------------------------------------------------------- 5. SVD dan low-rank
def gambar_rumah(n=64) -> np.ndarray:
    """Resep riset §7.5: indeks baris r dan kolom c bilangan bulat 0..63, dicat berurutan."""
    r, c = np.mgrid[0:n, 0:n]
    im = np.full((n, n), 0.15)
    im[(r >= 14) & (r <= 29) & (np.abs(c - 26) <= r - 14)] = 0.55      # atap bertangga
    im[(r >= 30) & (r <= 55) & (c >= 12) & (c <= 40)] = 0.75            # badan rumah
    im[(r >= 42) & (r <= 55) & (c >= 22) & (c <= 29)] = 0.35            # pintu
    im[(r - 14) ** 2 + (c - 48) ** 2 <= 81] = 0.95                      # matahari
    im[r >= 56] = 0.40                                                  # tanah
    return im


def komponen_rumah(n=64) -> dict:
    """Bagian-bagian gambar rumah di latar nol, untuk menunjukkan rank != kerumitan di mata."""
    r, c = np.mgrid[0:n, 0:n]
    f = lambda m: m.astype(np.float64)
    return {
        "persegi panjang": f((r >= 30) & (r <= 55) & (c >= 12) & (c <= 40)),
        "papan catur": (-1.0) ** (r + c),
        "lingkaran r = 9": f((r - 14) ** 2 + (c - 48) ** 2 <= 81),
        "segitiga bertangga": f((r >= 14) & (r <= 29) & (np.abs(c - 26) <= r - 14)),
    }


def derau_gauss(n=64, seed=2026) -> np.ndarray:
    """Matriks n x n berisi N(0, 1) dari mulberry32 + Box-Muller (urutan baris demi baris), sama dengan lab."""
    return Rng(seed).randn((n, n))


def lowrank(A, k):
    """A_k terbaik (Eckart-Young), error Frobenius langsung, dan energi yang ditangkap."""
    At = torch.tensor(A, dtype=torch.float64)
    U, S, Vh = torch.linalg.svd(At, full_matrices=False)
    Ak = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k]
    err = float(torch.linalg.norm(At - Ak))
    energi = float((S[:k] ** 2).sum() / (S ** 2).sum())
    return Ak.numpy(), err, energi, S.numpy()


def rank_numerik(S, tol=1e-9):
    return int((S > tol * S[0]).sum())


# ---------------------------------------------------------------- 6. dimensi tinggi
def simulasi_cos(d, N=2000, seed=None) -> dict:
    """N vektor Gaussian d dimensi; statistik cosine SEMUA pasangan, norma, dan jarak."""
    rng = np.random.default_rng(20261224 + d if seed is None else seed)
    X = rng.standard_normal((N, d))
    n = np.sqrt((X * X).sum(1))
    U = X / n[:, None]
    G = X @ X.T                                     # semua dot product (Gram)
    iu = np.triu_indices(N, 1)                      # pasangan i < j
    cs = (U @ U.T)[iu]
    d2 = n[:, None] ** 2 + n[None, :] ** 2 - 2 * G  # ||x - y||^2 tanpa membentuk selisih
    jarak = np.sqrt(np.maximum(d2[iu], 0))
    j0 = np.sqrt(np.maximum(d2[0, 1:], 0))          # dari titik ke-0 ke 1.999 titik lain
    return dict(d=d, pasangan=cs.size, cos_mean=cs.mean(), cos_sd=cs.std(), teori=1 / math.sqrt(d),
                frac_lt_01=(np.abs(cs) < 0.1).mean(), maks=np.abs(cs).max(),
                sudut_min=math.degrees(math.acos(min(1.0, np.abs(cs).max()))),
                norma_mean=n.mean(), norma_sd=n.std(), rasio_jarak0=j0.max() / j0.min(),
                jarak_per_akar2d=(jarak / math.sqrt(2 * d)).mean(),
                rms_jarak_per_akar2d=math.sqrt((jarak ** 2).mean() / (2 * d)))


def K_d(d):
    """Konstanta normalisasi densitas cosine f(c) = K_d (1 - c^2)^((d-3)/2)."""
    return math.exp(math.lgamma(d / 2) - 0.5 * math.log(math.pi) - math.lgamma((d - 1) / 2))


def statistik_paritas(seed, N, d):
    """Vektor uji paritas JS <-> Python (lab-dimensi-tinggi): urutan x[i][j] = rng.normal()."""
    X = Rng(seed).randn((N, d))
    n = np.sqrt((X * X).sum(1))
    U = X / n[:, None]
    cs = (U @ U.T)[np.triu_indices(N, 1)]
    return X[0, :3], n[0], float(U[0] @ U[1]), cs.std(), np.abs(cs).max(), n.mean()


# ---------------------------------------------------------------- main
def judul(s):
    print("\n" + "=" * 8 + " " + s + " " + "=" * max(4, 60 - len(s)))


def main(cepat=False):
    t0 = time.perf_counter()
    np.set_printoptions(precision=6, suppress=True)

    judul("1. vektor dan norma")
    v = [3, 4]
    print("v = (3, 4): L2", norma(v), " L1", norma(v, 1), " Linf", norma(v, "inf"), " unit", normalisasi(v))
    a, b = np.array([1.0, 2, 2]), np.array([2.0, -1, 2])
    print("a + b =", a + b, " |a+b| =", round(norma(a + b), 6), " (|a| + |b| = 6)")
    print("a - b =", a - b, " |a|_1 =", norma(a, 1), " |a|_inf =", norma(a, "inf"))

    judul("2. dot product, hukum cosinus, proyeksi")
    for nama, (x, y) in {"2D": ([2.0, 1], [1.0, 3]), "3D": ([1.0, 2, 2], [2.0, -1, 2])}.items():
        x, y = np.array(x), np.array(y)
        proj, perp = proyeksi(x, y)
        cth = cos_sim(x, y)
        print(f"{nama}: dot {x @ y:g}  cos {cth:.6f}  sudut {math.degrees(math.acos(cth)):.4f}°  "
              f"hukum cosinus {cek_hukum_cosinus(x, y)[0]:.6f} = {cek_hukum_cosinus(x, y)[1]:.6f}")
        print(f"    proj {proj}  sisa {perp}  sisa·b {perp @ y:.1e}  proyeksi skalar {x @ y / norma(y):.6f}")
    print("dot besar = searah DAN panjang, a = (1, 2, 2):")
    for b_ in ([0.5, 1, 1], [6, -3, 6], [2, 1, -2], [-1, -2, -2], [1, 0, 0]):
        print(f"    b = {str(b_):14s} dot {a @ np.array(b_, float):6.2f}   cos {cos_sim(a, b_):9.6f}   |b| {norma(b_):.4f}")
    Qm = np.array([[1, 2, 2], [2, 1, -2], [2, -2, 1]]) / 3
    print("Q Q^T = I:", np.allclose(Qm @ Qm.T, np.eye(3)), " det Q =", round(float(np.linalg.det(Qm)), 6))
    V4 = np.random.default_rng(7).standard_normal((4, 3))
    print("rotasi menjaga semua dot product: maks |selisih Gram| =", np.abs(V4 @ V4.T - (V4 @ Qm.T) @ (V4 @ Qm.T).T).max())

    judul("3. tiga ukuran kemiripan (q = (3, 1))")
    for s in (1.0, 0.5, 2.0, 5.0):
        p = peringkat(Q, KANDIDAT, s)
        A = p["nilai"]["A"]
        print(f"skala A {s}: dot {''.join(p['dot'])}  cos {''.join(p['cos'])}  euclid {''.join(p['euclid'])}   "
              f"A: dot {A['dot']:g} cos {A['cos']:.6f} euclid {A['euclid']:.6f}")
    p = peringkat(Q, KANDIDAT, 1.0, normalisasi_semua=True)
    print(f"normalisasi : dot {''.join(p['dot'])}  cos {''.join(p['cos'])}  euclid {''.join(p['euclid'])}")
    print("   ", {k: (round(v_['cos'], 6), round(v_['euclid'], 6)) for k, v_ in p["nilai"].items()})

    judul("4. matriks: Mp, det, rank (p = (1, 2, 3))")
    P = preset_matriks()
    pt = np.array([1.0, 2, 3])
    for nama, M in P.items():
        dd, rk = det_rank(M)
        print(f"{nama:24s} Mp = {M @ pt}   det {dd:6.3f}   rank {rk}")
    A_, B_ = P["rotasi z 90°"], P["geser xy"]
    e2 = np.array([0.0, 1, 0])
    print("A = rotasi z 90°, B = geser xy:  AB e2 =", (A_ @ B_) @ e2, "  BA e2 =", (B_ @ A_) @ e2)
    print("interpolasi rotasi 90° di t = 0,5: det =", round(det_rank(0.5 * np.eye(3) + 0.5 * A_)[0], 6))
    Pp = P["proyeksi bidang x+y+z=0"]
    print("P(1,1,1) =", Pp @ np.ones(3), " P(2,2,2) =", Pp @ (2 * np.ones(3)), " P(1,0,0) =", Pp @ np.array([1.0, 0, 0]),
          " P(2,1,1) =", Pp @ np.array([2.0, 1, 1]), " P^2 = P:", np.allclose(Pp @ Pp, Pp))
    C = np.array([[1, 2, 3], [4, 5, 6]]) @ np.array([[1, 0, 2, 1], [0, 1, 1, 2], [1, 1, 0, 1]])
    print("G3: (2x3)(3x4) =", C.tolist(), " kali-tambah", 2 * 3 * 4)
    print("logit GPT-2 small per token:", 768 * 50257, " untuk T = 1024:", 1024 * 768 * 50257)
    blok = 1771776 + 590592 + 2362368 + 2360064 + 3072
    print("parameter GPT-2 small:", 50257 * 768 + 1024 * 768 + 12 * blok + 1536,
          " kali-tambah layer linear per token:", 12 * (768 * 2304 + 768 * 768 + 2 * 768 * 3072) + 768 * 50257)

    judul("5. SVD dan aproksimasi rank-k")
    A23 = np.array([[3.0, 2, 2], [2, 3, -2]])
    A1, e1, en1, S = lowrank(A23, 1)
    print("2x3: S", S, " A_1", A1.round(6).tolist(), " err", round(e1, 6), " energi", round(en1, 6), " |A|_F", round(norma(A23.ravel()), 6))
    S2 = torch.linalg.svdvals(torch.tensor([[3.0, 0], [4, 5]], dtype=torch.float64)).numpy()
    print("[[3,0],[4,5]]: S", S2, " S1*S2 =", round(float(S2.prod()), 6))
    R = np.array([[5, 5, 0, 0, 1], [4, 5, 1, 0, 0], [5, 4, 0, 1, 0], [0, 1, 5, 4, 4], [1, 0, 4, 5, 5], [0, 0, 5, 5, 4]], float)
    _, _, _, SR = lowrank(R, 1)
    print("rating 6x5: S", SR, " rank", rank_numerik(SR))
    for k in range(0, 5):
        err = float(np.sqrt((SR[k:] ** 2).sum()))
        print(f"    k = {k}: err rumus {err:.6f}   err langsung {lowrank(R, k)[1] if k else norma(R.ravel()):.6f}   energi {float((SR[:k] ** 2).sum() / (SR ** 2).sum()):.6f}")
    H = gambar_rumah()
    _, _, _, SH = lowrank(H, 1)
    print("rumah 64x64: piksel (0,0) (14,48) (20,26) (45,25) (35,15) (60,10):",
          [float(H[i, j]) for i, j in ((0, 0), (14, 48), (20, 26), (45, 25), (35, 15), (60, 10))], " jumlah", round(float(H.sum()), 6))
    print("    |H|_F", round(norma(H.ravel()), 6), " rank", rank_numerik(SH), " S[:5]", SH[:5])
    for k in (1, 2, 4, 8, 16):
        _, err, en, _ = lowrank(H, k)
        print(f"    k = {k:2d}: err {err:.6f}  err rel {err / norma(H.ravel()):.6f}  energi {en:.6f}  angka disimpan {k * 128} dari 4096")
    for nama, M in komponen_rumah().items():
        print(f"    komponen {nama:20s} rank {rank_numerik(lowrank(M, 1)[3])}")
    Z = derau_gauss()
    _, _, _, SZ = lowrank(Z, 1)
    print("derau Gauss 64x64 (Rng(2026)): z[0,0..2]", Z[0, :3], " S1", round(float(SZ[0]), 6), " S64", round(float(SZ[-1]), 6), " rank", rank_numerik(SZ))
    for k in (1, 2, 8, 32):
        _, err, en, _ = lowrank(Z, k)
        print(f"    k = {k:2d}: energi {en:.6f}  err {err:.6f}")
    for (m, n, r) in ((768, 768, 8), (4096, 4096, 8), (4096, 4096, 64)):
        print(f"LoRA {m}x{n} r = {r}: {r * (m + n)} angka = {100 * r * (m + n) / (m * n):.2f} % dari {m * n}")

    judul("6. geometri dimensi tinggi")
    print("paritas RNG (seed, N, d) -> x0[:3], |x0|, cos(x0,x1), sd cos, maks |cos|, rata-rata norma")
    for sd, N, d in ((42, 50, 3), (42, 50, 768), (7, 100, 100), (2026, 20, 4096)):
        x0, n0, c01, csd, cmx, nm = statistik_paritas(sd, N, d)
        print(f"    {sd:4d} {N:3d} {d:4d}: {x0} {n0:.9f} {c01:.9f} {csd:.9f} {cmx:.9f} {nm:.9f}")
    print("K_d:", {d: round(K_d(d), 6) for d in (3, 10, 100, 768, 4096)})
    from scipy.stats import beta
    for d in (100, 768):
        a_ = (d - 1) / 2
        print(f"P(|cos| < 0,1) eksak d = {d}: {beta.cdf(0.55, a_, a_) - beta.cdf(0.45, a_, a_):.6f}")
    ds = (2, 3, 10, 100, 768) if cepat else (2, 3, 10, 100, 768, 4096)
    print("d | sd cos | 1/sqrt(d) | frac |cos|<0,1 | maks |cos| | sudut min | norma rata | norma sd | jarak maks/min (titik 0) | jarak/sqrt(2d) | rms")
    for d in ds:
        r = simulasi_cos(d)
        print(f"{d:4d} | {r['cos_sd']:.6f} | {r['teori']:.6f} | {100 * r['frac_lt_01']:6.2f} % | {r['maks']:.6f} | {r['sudut_min']:5.2f}° | "
              f"{r['norma_mean']:.4f} | {r['norma_sd']:.4f} | {r['rasio_jarak0']:7.2f} | {r['jarak_per_akar2d']:.3f} | {r['rms_jarak_per_akar2d']:.3f}   (|rata-rata cos| {abs(r['cos_mean']):.5f})")
    rng = np.random.default_rng(0)
    for dk in (8, 64, 512):
        q, k = rng.standard_normal((20000, dk)), rng.standard_normal((20000, dk))
        s = (q * k).sum(1)
        print(f"q·k, d_k = {dk:3d}: varians {s.var():.2f}  sd setelah dibagi sqrt(d_k) {(s / math.sqrt(dk)).std():.3f}")
    for d in (2, 3, 10, 20, 100):
        print(f"bola satuan / kubus [-1,1]^{d}: {math.pi ** (d / 2) / math.gamma(d / 2 + 1) / 2 ** d:.3e}   kulit 1 % terluar: {100 * (1 - 0.99 ** d):.2f} %")
    print(f"kulit 1 % terluar d = 768: {100 * (1 - 0.99 ** 768):.2f} %")
    from sklearn.random_projection import johnson_lindenstrauss_min_dim
    for n_ in (2000, 10 ** 6, 10 ** 9):
        print(f"JL k minimum n = {n_}:", [int(johnson_lindenstrauss_min_dim(n_, eps=e)) for e in (0.1, 0.2, 0.5)])
    if not cepat:
        X = np.random.default_rng(4096).standard_normal((2000, 4096))
        iu = np.triu_indices(2000, 1)
        sq = (X * X).sum(1)
        D0 = (sq[:, None] + sq[None, :] - 2 * X @ X.T)[iu]
        for k in (1024, 256):
            Rm = np.random.default_rng(k).standard_normal((4096, k)) / math.sqrt(k)
            Y = X @ Rm
            sy = (Y * Y).sum(1)
            rasio = (sy[:, None] + sy[None, :] - 2 * Y @ Y.T)[iu] / D0
            print(f"proyeksi acak 4096 -> {k}: {100 * np.mean(np.abs(rasio - 1) <= 0.1):.1f} % pasangan dalam ±10 %  "
                  f"(rentang {rasio.min():.3f}–{rasio.max():.3f}, {rasio.size} pasangan)")
    print(f"\nselesai dalam {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main(cepat="--cepat" in sys.argv)
