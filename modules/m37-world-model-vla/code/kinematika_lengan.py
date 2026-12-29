"""kinematika_lengan.py — kinematika maju lengan tiga sendi + dua sumber aksi (modul M37, acuan Lab 37.3).

[dijalankan] Python 3.12 + numpy 2.5.5 + RNG kursus (project/llm_mini/rng.py) supaya offset acak sama dengan lab.

Penyederhanaan yang disengaja (ditulis juga di halaman):
  * aksi = target sudut sendi ABSOLUT (RT-2 sebenarnya memakai delta pose ujung lengan);
  * sumber "expert" BUKAN model flow matching: hanya bentuk keluarannya (potongan kontinu 50 Hz, H = 50,
    25 langkah dijalankan) dengan variasi acak antarpotongan;
  * tanpa dinamika motor, gravitasi, atau batas kecepatan. Panjang link ilustratif.

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\kinematika_lengan.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

L1, L2, L3 = 0.30, 0.35, 0.30            # tiang, lengan atas, lengan bawah (meter, ilustratif)
F_CTRL, T_TOTAL = 50, 4.0                # kendali 50 Hz selama 4 detik -> 200 langkah
RANGE = np.array([[-np.pi, np.pi], [-np.pi / 2, np.pi / 2], [-2.5, 0.5]])   # rentang tiap sendi untuk bin


def fk(q):
    """q = [theta1 yaw basis, theta2 pitch bahu, theta3 pitch siku] (radian) -> posisi ujung lengan (x, y, z)."""
    q = np.atleast_2d(q)
    t1, t2, t3 = q[:, 0], q[:, 1], q[:, 2]
    r = L2 * np.cos(t2) + L3 * np.cos(t2 + t3)              # jarak horizontal dari sumbu basis
    z = L1 + L2 * np.sin(t2) + L3 * np.sin(t2 + t3)
    return np.stack([r * np.cos(t1), r * np.sin(t1), z], axis=1)


def reference(n: int = int(F_CTRL * T_TOTAL)):
    """Lintasan sendi acuan pada 50 Hz (t = k/50)."""
    t = np.arange(n) / F_CTRL
    return np.stack([0.8 * np.sin(2 * np.pi * t / 4.0),
                     0.6 + 0.3 * np.sin(2 * np.pi * t / 2.0),
                     -1.0 + 0.4 * np.cos(2 * np.pi * t / 4.0)], axis=1)


def quantize(q, B: int):
    """Tiap sendi dikuantisasi ke pusat salah satu dari B bin pada rentangnya."""
    lo, hi = RANGE[:, 0], RANGE[:, 1]
    d = (hi - lo) / B
    idx = np.minimum(np.floor((np.clip(q, lo, hi) - lo) / d), B - 1)
    return lo + (idx + 0.5) * d


def source_tokens(ref, B: int = 256, f_tok: float = 5):
    """Token aksi: target dikuantisasi B bin, diperbarui f_tok kali per detik, ditahan di antaranya (zero-order hold)."""
    hold = int(round(F_CTRL / f_tok))
    out = np.empty_like(ref)
    for k in range(len(ref)):
        out[k] = quantize(ref[(k // hold) * hold], B)
    return out


def source_expert(ref, H: int = 50, execute: int = 25, sigma: float = 0.0, seed: int = 7):
    """Bentuk keluaran action expert: potongan kontinu H langkah pada 50 Hz, diganti tiap `execute` langkah.
    Tiap potongan membawa offset acak N(0, sigma^2) per sendi (meniru variasi antarsampel)."""
    r = Rng(seed)
    out = np.empty_like(ref)
    for c0 in range(0, len(ref), execute):
        off = np.array([r.normal() for _ in range(3)]) * sigma
        out[c0:c0 + execute] = ref[c0:c0 + execute] + off
    return out


def metrics(q_exec, q_ref) -> dict:
    """Galat ujung lengan (mm), RMS jerk (beda hingga orde 3 posisi ujung / dt^3, m/s^3), loncatan maks (mm)."""
    p, pr = fk(q_exec), fk(q_ref)
    dt = 1.0 / F_CTRL
    err = np.linalg.norm(p - pr, axis=1)
    jerk = (p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3]) / dt ** 3
    jerk_rms = np.sqrt(np.mean(np.sum(jerk ** 2, axis=1)))
    step = np.linalg.norm(np.diff(p, axis=0), axis=1).max()
    return dict(err_mean_mm=round(float(err.mean()) * 1000, 3), err_max_mm=round(float(err.max()) * 1000, 3),
                jerk_rms=round(float(jerk_rms), 3), loncatan_maks_mm=round(float(step) * 1000, 3))


def main() -> None:
    for q in [[0, 0, 0], [0, np.pi / 2, 0], [np.pi / 2, 0, -np.pi / 2], [0.5, 0.3, -0.8], [-1.0, 1.0, -2.0]]:
        print("fk", np.round(q, 6).tolist(), "->", np.round(fk(np.array(q, float))[0], 6).tolist())
    ref = reference()
    print("ref", ref.shape, "ref[0] =", ref[0].round(6).tolist(), "ref[100] =", ref[100].round(6).tolist())
    print("acuan vs acuan:", metrics(ref, ref))
    for B, f in [(256, 5), (16, 5), (256, 50), (64, 10), (16, 50)]:
        print(f"token B={B:3d} f_tok={f:2d} Hz:", metrics(source_tokens(ref, B, f), ref))
    for s in [0.0, 0.02, 0.05]:
        print(f"expert sigma={s}:", metrics(source_expert(ref, sigma=s), ref))


if __name__ == "__main__":
    main()
