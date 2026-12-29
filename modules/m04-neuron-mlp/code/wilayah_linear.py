"""wilayah_linear.py — cek numerik jumlah wilayah linear satu hidden layer ReLU di input 2D (M04).

n neuron ReLU = n garis lipatan w_k . x + b_k = 0. Untuk garis dalam posisi umum (tidak ada yang sejajar,
tidak ada tiga yang melalui satu titik), setiap wilayah menyentuh paling sedikit satu titik potong (n >= 2).
Jadi semua wilayah ditemukan dengan mengambil sampel di empat sektor kecil di sekitar setiap titik potong,
lalu menghitung pola aktif/tidak-aktif (tanda w_k . x + b_k) yang berbeda.
Rumus pembanding: 1 + n + C(n, 2) (Zaslavsky 1975; Pascanu dkk. 2013; Montufar dkk. 2014).
Tidak ada training. Jalankan:  python wilayah_linear.py
"""
import itertools
import math

import numpy as np

rng = np.random.default_rng(0)


def hitung_wilayah(W, b, eps=1e-6):
    n = len(b)
    if n == 1:
        return 2
    pola = set()
    for i, j in itertools.combinations(range(n), 2):
        A = np.array([W[i], W[j]])
        p = np.linalg.solve(A, -np.array([b[i], b[j]]))        # titik potong garis i dan j
        u, v = W[i] / np.linalg.norm(W[i]), W[j] / np.linalg.norm(W[j])
        for si in (-1, 1):
            for sj in (-1, 1):
                q = p + eps * (si * u + sj * v)                  # satu titik di tiap sektor
                pola.add(tuple((W @ q + b > 0).astype(int)))
    return len(pola)


print(" n  rumus  hitung")
for n in range(1, 11):
    sudut = rng.uniform(0, math.pi, n)
    W = np.stack([np.cos(sudut), np.sin(sudut)], 1)
    b = rng.uniform(-0.5, 0.5, n)
    print(f"{n:2d} {1 + n + math.comb(n, 2):6d} {hitung_wilayah(W, b):7d}")

# tiga garis lab-ruang-dilipat: w_k . x = 0,36 (segitiga) -> 7 wilayah, pola 111 tidak muncul
W3 = np.array([[0.0, 1.0], [-0.866025, -0.5], [0.866025, -0.5]])
b3 = np.full(3, -0.36)
print("segitiga lab-ruang-dilipat:", hitung_wilayah(W3, b3), "wilayah")
# tiga garis melalui satu titik (bukan posisi umum) -> 6 wilayah
W4 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) / np.array([[1.0], [1.0], [math.sqrt(2)]])
print("tiga garis melalui titik asal:", len({tuple((W4 @ np.array([math.cos(t), math.sin(t)]) > 0).astype(int)) for t in np.linspace(0, 2 * math.pi, 3601)}), "wilayah")
