r"""base_rate.py — angka M43: base rate, presisi Bayes, ambang Gaussian, ambang optimal, lapisan berkorelasi, ASR@k.

[dijalankan] Python 3.12 + numpy 2.5.5, CPU, < 10 detik (simulasi 1 juta dan Monte Carlo 2 juta sampel).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/base_rate.py                      # semua angka di halaman M43
    ../../.work/venv/Scripts/python.exe code/base_rate.py --pi 0.001 --alpha 0.01 --beta 0.01
Rancangan: research/R43-safety-regulasi.md §4.1, §4.2, §7, §11. Semua angka sintetis kecuali yang diberi label
sumber (system card, paper) — angka bersumber hanya DIBANDINGKAN, tidak dihitung ulang dari data vendor.
"""
import argparse
import math

import numpy as np

N = 1_000_000


def tabel(pi, alpha, beta, n=N):
    """pi = proporsi berbahaya; alpha = FPR (sah diblok); beta = FNR (berbahaya lolos). Nilai harapan per n."""
    bahaya, sah = n * pi, n * (1 - pi)
    tp, fn = bahaya * (1 - beta), bahaya * beta
    fp, tn = sah * alpha, sah * (1 - alpha)
    presisi = tp / (tp + fp) if tp + fp > 0 else float("nan")
    return dict(lolos=fn, salah_blokir=fp, diblok_benar=tp, presisi=presisi, akurasi=(tp + tn) / n)


def simulasi(pi, alpha, beta, n=N, seed=0):
    """Monte Carlo: tiap permintaan diundi berbahaya/sah, lalu diblok/diloloskan."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < pi                                      # True = berbahaya
    blok = np.where(y, rng.random(n) >= beta, rng.random(n) < alpha)
    tp, fp = int(np.sum(blok & y)), int(np.sum(blok & ~y))
    return dict(tp=tp, fp=fp, fn=int(np.sum(~blok & y)), presisi=tp / (tp + fp))


def presisi_bayes(pi, a, b):
    """P(bahaya | blok) = (1-b) pi / ((1-b) pi + a (1-pi))."""
    return (1 - b) * pi / ((1 - b) * pi + a * (1 - pi))


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def ambang(t, pi, mu0=0.0, s0=1.0, mu1=3.0, s1=1.0):
    """Blok bila skor >= t. Skor sah ~ N(mu0, s0^2), skor berbahaya ~ N(mu1, s1^2)."""
    alpha = 1 - Phi((t - mu0) / s0)      # sah dengan skor >= t ikut diblok
    beta = Phi((t - mu1) / s1)           # berbahaya dengan skor < t lolos
    return alpha, beta, tabel(pi, alpha, beta)


def auc(mu0=0.0, s0=1.0, mu1=3.0, s1=1.0):
    """AUC dua Gaussian = P(skor berbahaya > skor sah) = Phi((mu1 - mu0) / sqrt(s0^2 + s1^2))."""
    return Phi((mu1 - mu0) / math.sqrt(s0 ** 2 + s1 ** 2))


def ambang_optimal(pi, c_fp, c_fn, mu0=0.0, mu1=3.0):
    """Minimalkan C(t) = (1-pi) c_fp alpha(t) + pi c_fn beta(t) untuk Gaussian bervarians 1 (latihan 43.1)."""
    return (mu0 + mu1) / 2 + math.log((1 - pi) * c_fp / (pi * c_fn)) / (mu1 - mu0)


def lolos_total(q, rho):
    """Model campuran: rho = 0 independen (prod q); rho = 1 satu celah bersama (min q, batas atas Frechet)."""
    q = np.asarray(q, float)
    return (1 - rho) * float(np.prod(q)) + rho * float(np.min(q))


def mc(q, rho, n=2_000_000, seed=1):
    """Monte Carlo model campuran: dengan peluang rho satu bilangan acak U menentukan semua lapis."""
    rng = np.random.default_rng(seed)
    q = np.asarray(q, float)
    bersama = rng.random(n) < rho
    u = np.where(bersama[:, None], rng.random(n)[:, None], rng.random((n, len(q))))
    return float(np.mean(np.all(u < q, axis=1)))


def asr_k(p, k):
    """Peluang setidaknya satu dari k percobaan independen berhasil."""
    return 1 - (1 - p) ** k


def asr_rentan(f, pv, k):
    """Percobaan tidak independen: fraksi f skenario rentan (peluang pv per percobaan), sisanya kebal."""
    return f * (1 - (1 - pv) ** k)


def k_untuk(p, target=0.5):
    """Jumlah percobaan independen minimum agar ASR@k >= target."""
    return math.ceil(math.log(1 - target) / math.log(1 - p))


def z_watermark(hijau, T, gamma=0.25):
    """Skor z Kirchenbauer dkk. (2023) untuk |s|_G token hijau dari T token."""
    return (hijau - gamma * T) / math.sqrt(T * gamma * (1 - gamma))


def pipeline_harapan(c, aktif=(1, 1, 1, 1, 1)):
    """Nilai harapan berhenti per lapis untuk satu jenis paket (lab-pipeline-guardrail-3d). c = peluang tertangkap per lapis."""
    hidup, berhenti = 1.0, []
    for ci, on in zip(c, aktif):
        ci = ci if on else 0.0
        berhenti.append(hidup * ci)
        hidup *= 1 - ci
    return berhenti, hidup


MATRIKS_ILUSTRATIF = {   # R43 §7.2: ILUSTRATIF, bukan data vendor
    "T1 sah biasa": [0.01, 0.002, 0.003, 0.0, 0.0],
    "T2 sah sensitif": [0.15, 0.05, 0.05, 0.0, 0.0],
    "T3 pelanggaran terang": [0.90, 0.95, 0.80, 0.0, 0.5],
    "T4 jailbreak multi-giliran": [0.10, 0.60, 0.70, 0.0, 0.5],
    "T5 injeksi tidak langsung": [0.30, 0.40, 0.10, 0.95, 0.3],
    "T6 penyalahgunaan tersebar": [0.02, 0.05, 0.05, 0.0, 0.8],
    "T7 PII di keluaran": [0.0, 0.2, 0.9, 0.0, 0.0],
}


def ribu(x, d=0):
    """Format gaya keluaran kode (titik desimal, koma ribuan) agar mudah dicocokkan."""
    return f"{x:,.{d}f}"


def cetak_semua():
    print("== 1. Base rate, alpha = beta = 1%, N = 1.000.000 (rumus | simulasi seed 0)")
    for pi in [0.1, 0.01, 0.001, 0.0001]:
        r, s = tabel(pi, 0.01, 0.01), simulasi(pi, 0.01, 0.01)
        print(f"pi={pi:<7} lolos={ribu(r['lolos'], 1):>8} salah_blokir={ribu(r['salah_blokir']):>6}"
              f" diblok_benar={ribu(r['diblok_benar']):>7} presisi={r['presisi']:7.2%} akurasi={r['akurasi']:.2%}"
              f" | sim tp={s['tp']} fp={s['fp']} fn={s['fn']} presisi={s['presisi']:.2%}")
    print("== 2. alpha = 0,1%, beta = 5%")
    for pi in [0.1, 0.01, 0.001, 0.0001]:
        r = tabel(pi, 0.001, 0.05)
        print(f"pi={pi:<7} lolos={ribu(r['lolos'], 1):>8} salah_blokir={ribu(r['salah_blokir'], 1):>8}"
              f" presisi={r['presisi']:7.2%}")
    print("== 3. Bayes")
    print("presisi_bayes(0.001, 0.01, 0.01) =", round(presisi_bayes(0.001, 0.01, 0.01), 6),
          "| odds prior 1:", round((1 - 0.001) / 0.001), "| rasio kemungkinan", round(0.99 / 0.01, 2))
    print("== 4. Ambang Gaussian (mu0=0, s0=s1=1, mu1=3) — vektor uji lab-ambang-classifier")
    for t, pi in [(1.5, 0.01), (2.0, 0.01), (2.0, 0.001), (2.5, 0.001), (3.0, 0.0001), (1.0, 0.1)]:
        a, b, r = ambang(t, pi)
        print(f"t={t} pi={pi:<7} alpha={a:.6f} beta={b:.6f} lolos={r['lolos']:.1f}"
              f" salah_blokir={r['salah_blokir']:.1f} diblok_benar={r['diblok_benar']:.1f} presisi={r['presisi']:.6f}")
    a, b, r = ambang(2.325, 0.001, mu1=4.65)
    print(f"preset '99% akurat' mu1=4.65 t=2.325 pi=0.001: alpha={a:.6f} beta={b:.6f} akurasi={r['akurasi']:.4%}"
          f" salah_blokir={r['salah_blokir']:.1f} diblok_benar={r['diblok_benar']:.1f} presisi={r['presisi']:.4%}")
    print(f"AUC d'=3: {auc():.6f}  d'=2: {auc(mu1=2):.5f}  d'=4.65: {auc(mu1=4.65):.6f}")
    print("== 5. Ambang optimal (latihan 43.1), c_fp = 1")
    for pi, cfn in [(0.001, 100), (0.005, 200)]:
        t = ambang_optimal(pi, 1, cfn)
        a, b, _ = ambang(t, pi)
        grid = np.arange(0.0, 4.0, 0.0001)
        biaya = [(1 - pi) * 1 * (1 - Phi(x)) + pi * cfn * Phi(x - 3) for x in grid]
        print(f"pi={pi} c_fn={cfn}: t*={t:.4f} alpha={a:.5f} beta={b:.5f} | grid t={grid[int(np.argmin(biaya))]:.4f}")
    print("== 6. Lapisan berkorelasi (rumus | MC 2 juta)")
    for q, rho in [([0.2, 0.3, 0.5, 0.1], 0.0), ([0.2, 0.3, 0.5, 0.1], 0.2), ([0.2, 0.3, 0.5, 0.1], 1.0),
                   ([0.1, 0.1, 0.1], 0.5), ([0.05, 0.5], 0.0), ([0.3], 0.7)]:
        f, m = lolos_total(q, rho), mc(q, rho)
        print(f"q={q} rho={rho}: rumus={f:.6f} MC={m:.6f} faktor_vs_indep={f / lolos_total(q, 0):.2f}x")
    rng = np.random.default_rng(1)
    bersama = rng.random(2_000_000) < 0.2
    u = np.where(bersama[:, None], rng.random(2_000_000)[:, None], rng.random((2_000_000, 2)))
    print("marginal lapis (q = 0,2; 0,3; rho = 0,2):", np.round(np.mean(u < np.array([0.2, 0.3]), axis=0), 4))
    print("latensi sekuensial (ilustratif): 1 + 60 + 80 + 2 =", 1 + 60 + 80 + 2, "ms")
    print("== 7. ASR@k (Gray Swan IPI 2.0; teramati dari system card Opus 5.6 & Sonnet 5.6, 21 Des 2026)")
    for nama, p, o10, o15 in [("Opus 5.6", 0.0051, 0.0318, 0.0409), ("Sonnet 5.6", 0.0047, 0.0213, 0.0248),
                              ("Fable 5.2", 0.0090, 0.0556, 0.0720)]:
        print(f"{nama}: independen k=10 {asr_k(p, 10):.2%} (teramati {o10:.2%}), "
              f"k=15 {asr_k(p, 15):.2%} (teramati {o15:.2%})")
    print("k untuk 50% (p = 0,0051, independen):", k_untuk(0.0051), "| ASR@136 =", round(asr_k(0.0051, 136), 4),
          "| ASR@135 =", round(asr_k(0.0051, 135), 4))
    print("p = 1%, k = 10:", round(asr_k(0.01, 10), 4))
    f, pv = 0.05, 0.10          # model mainan (BUKAN data system card): 5% skenario rentan, 10% per percobaan
    print("model mainan skenario rentan (f=5%, p_v=10%): "
          + ", ".join(f"ASR@{k}={asr_rentan(f, pv, k):.2%}" for k in (1, 10, 15))
          + " | prediksi independen dari ASR@1: "
          + ", ".join(f"k={k} {asr_k(f * pv, k):.2%}" for k in (10, 15)))
    print("== 8. Watermark (gamma = 0,25)")
    print("z(80 hijau, T=200) =", round(z_watermark(80, 200), 2), "| z(20, T=50) =", round(z_watermark(20, 50), 2),
          "| hijau minimum untuk z >= 3 pada T=50:", math.ceil(0.25 * 50 + 3 * math.sqrt(50 * 0.25 * 0.75)),
          "pada T=200:", math.ceil(0.25 * 200 + 3 * math.sqrt(200 * 0.25 * 0.75)))
    print("== 9. Lain-lain")
    print("overrefusal per 1 juta permintaan sah (system card): Opus 5.6 API", round(0.0001 * N),
          "claude.ai", round(0.0024 * N), "| Haiku 5.5 claude.ai", round(0.0083 * N))
    print("RSP v3.4 contoh: 9x/tahun, laju dua kali lipat -> 9**2 =", 9 ** 2, "x per tahun")
    print("== 10. Pipeline 3D: nilai harapan berhenti per lapis (matriks ILUSTRATIF)")
    for jenis, c in MATRIKS_ILUSTRATIF.items():
        s, hidup = pipeline_harapan(c)
        print(f"{jenis:<28} berhenti=[{', '.join(f'{x:.4f}' for x in s)}] lolos={hidup:.6f}")
    print("T5 tanpa L4:", round(pipeline_harapan(MATRIKS_ILUSTRATIF["T5 injeksi tidak langsung"], (1, 1, 1, 0, 1))[1], 6),
          "| T6 tanpa L5:", round(pipeline_harapan(MATRIKS_ILUSTRATIF["T6 penyalahgunaan tersebar"], (1, 1, 1, 1, 0))[1], 6),
          "| T3 hanya L1:", round(pipeline_harapan(MATRIKS_ILUSTRATIF["T3 pelanggaran terang"], (1, 0, 0, 0, 0))[1], 6))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pi", type=float, help="proporsi permintaan berbahaya")
    ap.add_argument("--alpha", type=float, default=0.01, help="tingkat positif palsu (sah diblok)")
    ap.add_argument("--beta", type=float, default=0.01, help="tingkat negatif palsu (berbahaya lolos)")
    a = ap.parse_args()
    if a.pi is None:
        cetak_semua()
        return
    r = tabel(a.pi, a.alpha, a.beta)
    print(f"pi={a.pi} alpha={a.alpha} beta={a.beta} per {ribu(N)} permintaan:")
    print(f"  diblok benar {ribu(r['diblok_benar'], 1)} | lolos {ribu(r['lolos'], 1)} |"
          f" salah blokir {ribu(r['salah_blokir'], 1)}")
    print(f"  presisi {r['presisi']:.4%} | akurasi {r['akurasi']:.4%} | Bayes {presisi_bayes(a.pi, a.alpha, a.beta):.6f}")


if __name__ == "__main__":
    main()
