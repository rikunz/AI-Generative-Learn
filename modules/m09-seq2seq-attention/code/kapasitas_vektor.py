"""Model kapasitas "satu vektor" untuk lab-bottleneck mode B [dijalankan].

Hitungan non-neural (numpy). Sekuens T simbol (dari V jenis) diikat ke SATU vektor d dimensi:
    h_t = r_t ⊙ E[x_t]      (r_t: kunci posisi acak ±1, E[v]: embedding acak bernorma 1)
    c   = Σ_t h_t           (bottleneck: ukurannya tetap d, berapa pun T)
lalu dibaca ulang:  pred_t = argmax_v E[v] · (r_t ⊙ c).
Versi "dengan attention" membaca h_t satu per satu, sehingga selalu benar (akurasi 1).

Lab di browser menjalankan algoritme yang sama dengan RNG lain (mulberry32), jadi angkanya
cocok dengan tabel ini dalam galat Monte Carlo (±0,03 untuk N = 300), bukan digit per digit.

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\kapasitas_vektor.py
"""
import numpy as np


def akurasi(d, V, T, trials, rng):
    ok = tot = 0
    for _ in range(trials):
        E = rng.standard_normal((V, d))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        R = rng.choice([-1.0, 1.0], size=(T, d))
        x = rng.integers(0, V, size=T)
        c = (R * E[x]).sum(0)                  # SATU vektor untuk seluruh sekuens
        pred = np.argmax((R * c) @ E.T, axis=1)  # buka ikatan per posisi, cocokkan ke semua simbol
        ok += int((pred == x).sum())
        tot += T
    return ok / tot


if __name__ == "__main__":
    rng = np.random.default_rng(0)             # urutan dan seed sama dengan skrip riset R09
    Ts = (1, 2, 4, 8, 12, 16, 24, 32)
    print("V = 8; 4000 percobaan untuk T < 16, 1500 untuk T >= 16")
    print("d \\ T " + "".join(f"{T:>7d}" for T in Ts))
    for d in (8, 16, 32, 64):
        row = [akurasi(d, 8, T, 4000 if T < 16 else 1500, rng) for T in Ts]
        print(f"d = {d:<3d}" + "".join(f"{a:7.3f}" for a in row))
    rng4 = np.random.default_rng(4)
    row = [akurasi(4, 8, T, 4000 if T < 16 else 1500, rng4) for T in Ts]
    print("d = 4  " + "".join(f"{a:7.3f}" for a in row), "(seed terpisah)")
    print("simpangan derau ~ sqrt((T-1)/d), d = 32:", [round(((T - 1) / 32) ** 0.5, 3) for T in (4, 8, 16)])
    print("tebakan acak 1/V untuk V = 8:", 1 / 8)
