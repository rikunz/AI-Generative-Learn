"""Ukur laju perkalian matriks CPU (GFLOP/s) untuk menimbang biaya training vs inference — M00 §2.

Tingkat verifikasi: [dijalankan] (hitungan non-neural, bukan training), 24 Des 2026.
Perkalian (n x n) @ (n x n) butuh 2 n^3 FLOP: n^3 perkalian dan ~n^3 penjumlahan.
Angka bergantung mesin dan beban: di mesin pembuat kursus beberapa agent berjalan paralel dan venv
membatasi torch ke 4 thread (OMP_NUM_THREADS=4). Tulis hasilnya sebagai rentang, bukan angka pasti.

Jalankan dari folder ini:  python ukur_matmul.py
"""
import time

import torch

torch.set_num_threads(4)
n, ulang = 2048, 10
a, b = torch.randn(n, n), torch.randn(n, n)
_ = a @ b  # pemanasan

hasil = []
for _ in range(3):
    t0 = time.perf_counter()
    for _ in range(ulang):
        _ = a @ b
    dt = time.perf_counter() - t0
    hasil.append(2 * n**3 * ulang / dt / 1e9)

lo, hi = min(hasil), max(hasil)
print(f"thread torch {torch.get_num_threads()}, matriks {n}x{n} fp32, {ulang} kali per ronde")
print("GFLOP/s per ronde:", ", ".join(f"{g:.0f}" for g in hasil))

# Pembanding (aturan praktis 2N dan 6N FLOP per token, Kaplan dkk. 2020; turunan di M16)
N, D = 1e9, 1e12                 # model dense 1 miliar parameter, 1 triliun token
train = 6 * N * D                # 6e21 FLOP
jawab = 2 * N * 1_000            # 1.000 token keluaran: 2e12 FLOP
detik_per_tahun = 365.25 * 24 * 3600
for g in (lo, hi):
    print(f"pada {g:.0f} GFLOP/s: training 6e21 FLOP = {train / (g * 1e9) / detik_per_tahun:,.0f} tahun;"
          f" jawaban 1.000 token = {jawab / (g * 1e9):.1f} detik")
