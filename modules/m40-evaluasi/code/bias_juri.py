"""[dijalankan] M40 · Model juri bias untuk lab-bias-juri: rumus analitik + Monte Carlo (mulberry32).

Acuan: research/R40-evaluasi.md §2.7 dan §7.5. Juri memilih X dengan peluang
    P(pilih X) = σ(s·y + b_pos·u + b_diri·k)
y = +1 bila X memang lebih baik (−1 bila tidak), u = +1 bila X ditampilkan pertama (−1 bila kedua),
k = +1 bila juri sekeluarga dengan X, −1 bila sekeluarga dengan Y, 0 bila netral.
Model ini sengaja sederhana (bukan model juri nyata); gunanya memperlihatkan apa yang dihapus dan apa yang tidak
dihapus oleh tukar posisi dan panel juri.

Jalankan dari modules/m40-evaluasi/:  ../../.work/venv/Scripts/python.exe -I code/bias_juri.py
"""
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")   # -I mengabaikan PYTHONIOENCODING; teks memuat θ, ±, →
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402


def sig(t):
    return 1 / (1 + math.exp(-t))


def rate(q, s, b, c, mode):
    """Tingkat menang X yang terukur (analitik). c = b_diri·k."""
    if mode == "acak":
        good = 0.5 * sig(s + b + c) + 0.5 * sig(s - b + c)
        bad = 0.5 * sig(-s + b + c) + 0.5 * sig(-s - b + c)
    elif mode == "X_pertama":
        good, bad = sig(s + b + c), sig(-s + b + c)
    elif mode == "tukar":                      # dua urutan; menang hanya bila konsisten, selain itu seri 0,5
        def both(sx):
            a, bb = sig(sx + b + c), sig(sx - b + c)
            return a * bb + 0.5 * (a * (1 - bb) + (1 - a) * bb)
        good, bad = both(s), both(-s)
    else:
        raise ValueError(mode)
    return q * good + (1 - q) * bad


def panel(q, s, b, cs):
    """Tiga juri (keluarga X: +cs, keluarga Y: −cs, netral: 0), masing-masing urutan acak; mayoritas."""
    def px(sx):
        a, bq, cq = (0.5 * sig(sx + b + cc) + 0.5 * sig(sx - b + cc) for cc in (cs, -cs, 0.0))
        return a * bq * cq + a * bq * (1 - cq) + a * (1 - bq) * cq + (1 - a) * bq * cq
    return q * px(s) + (1 - q) * px(-s)


def mc_acak(q, s, b, c, M, seed):
    """Monte Carlo mode acak: tepat 3 uniform per pasangan (X lebih baik? X pertama? juri memilih X?)."""
    r = Rng(seed)
    win = 0
    for _ in range(M):
        y = 1 if r.uniform() < q else -1
        u = 1 if r.uniform() < 0.5 else -1
        win += r.uniform() < sig(s * y + b * u + c)
    return win / M


if __name__ == "__main__":
    print("q    s    b_pos b_diri | acak   X_pertama tukar  | panel")
    for (q, s, b, c) in [(0.5, 2, 1, 0), (0.5, 2, 1, 0.5), (0.5, 2, 0, 0.5), (0.6, 2, 1, 0), (0.6, 2, 1, 1.0)]:
        pn = panel(q, s, b, c)
        print(f"{q:<4} {s:<4} {b:<5} {c:<6} | {rate(q, s, b, c, 'acak'):.4f} {rate(q, s, b, c, 'X_pertama'):.4f}    "
              f"{rate(q, s, b, c, 'tukar'):.4f} | {pn:.4f}")
    print(f"acuan juri tanpa bias: q 0,5 → {0.5 * sig(2) + 0.5 * sig(-2):.4f}; q 0,6 → {0.6 * sig(2) + 0.4 * sig(-2):.4f}; "
          f"akurasi juri σ(s=2) = {sig(2):.4f}")
    print(f"MC acak (q 0,5, s 2, b_pos 1, b_diri 0,5, M 20.000, seed 7) = {mc_acak(0.5, 2, 1, 0.5, 20000, 7):.4f} "
          f"(analitik {rate(0.5, 2, 1, 0.5, 'acak'):.4f})")
    print(f"MC acak M 1.000, seed 7 = {mc_acak(0.5, 2, 1, 0.5, 1000, 7):.4f}")
