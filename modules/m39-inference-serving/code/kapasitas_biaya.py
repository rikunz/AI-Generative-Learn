r"""Rantai hitung kapasitas dan biaya serving: batas lebar pita, roofline, biaya per 1M token, titik impas, replika
(hukum Little + Erlang C). [dijalankan] — hitungan non-neural, pustaka standar saja, < 1 detik.

Rumus = research/R39-inference-serving.md §2.2 dan §2.9; angka keluaran = vektor uji Lab 39.4 dan Lab 39.5.
Semua throughput di sini adalah BATAS ATAS atau angka bersumber yang diberi label; bukan pengukuran mesin kursus.

    cd modules/m39-inference-serving
    ..\..\.work\venv\Scripts\python.exe code\kapasitas_biaya.py
"""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):  # Windows: pipa/berkas memakai cp1252, sehingga λ, ×, → gagal dicetak
    sys.stdout.reconfigure(encoding="utf-8")

import math


def batas_decode(n_params: float, byte_per_param: float, bw_TBs: float) -> float:
    """Batas atas token/dtk satu urutan, konteks pendek: lebar pita ÷ byte bobot yang dibaca per token."""
    return bw_TBs * 1e12 / (n_params * byte_per_param)


def roofline(n_params, b, bw_TBs, flops_T, B, ctx, kv_bytes_per_token):
    """Waktu langkah decode = max(waktu baca memori, waktu hitung); bobot dibaca sekali, KV tiap urutan sendiri."""
    w, kv = n_params * b, B * ctx * kv_bytes_per_token
    t = max((w + kv) / (bw_TBs * 1e12), 2 * n_params * B / (flops_T * 1e12))
    return {"B": B, "kv_GB": kv / 1e9, "tpot_ms": t * 1000, "tok_s": B / t, "intensitas": 2 * n_params * B / (w + kv)}


def usd_per_1M(harga_per_jam: float, tok_s: float, utilisasi: float) -> float:
    """USD per 1M token = H / (R · 3.600 · u) × 10⁶."""
    return harga_per_jam / (tok_s * 3600 * utilisasi) * 1e6


def impas(harga_per_jam: float, n_gpu: int, api_usd_per_1M: float, jam_per_bulan: int = 730):
    """Biaya tetap self-host 24/7 vs API berbayar per token → volume impas (token/bulan) dan rata-rata token/dtk."""
    tetap = harga_per_jam * n_gpu * jam_per_bulan
    v = tetap / api_usd_per_1M * 1e6
    return tetap, v, v / (jam_per_bulan * 3600)


def erlang_c(c: int, a: float) -> float:
    """Peluang menunggu pada antrean M/M/c (c server, beban a = λ·S Erlang); rekursi Erlang B yang stabil."""
    if a >= c:
        return 1.0
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return c * b / (c - a * (1 - b))


def replika(lam, S, slot, target_tunggu, p=0.95, rho_max=0.8, n_max=200):
    """Aturan utilisasi ⌈λS/(slot·ρ_max)⌉ dan jumlah replika minimum agar persentil-p waktu tunggu ≤ target (M/M/c)."""
    a = lam * S
    aturan = math.ceil(a / (slot * rho_max))
    for n in range(1, n_max + 1):
        c = n * slot
        if c <= a:
            continue
        C = erlang_c(c, a)
        wq = 0.0 if C <= 1 - p else math.log(C / (1 - p)) / (c / S - lam)
        if wq <= target_tunggu:
            return {"beban": a, "aturan": aturan, "erlang_n": n, "C": C, "p95_tunggu": wq, "utilisasi": a / c}
    return None


def p95_tunggu(lam, S, n, slot, p=0.95):
    c, a = n * slot, lam * S
    if a >= c:
        return float("inf"), 1.0, a / c
    C = erlang_c(c, a)
    return (0.0 if C <= 1 - p else math.log(C / (1 - p)) / (c / S - lam)), C, a / c


if __name__ == "__main__":
    L8B, KV8B = 8_030_261_248, 131_072
    print("== Batas atas decode, batch 1 (perkiraan orde besaran)")
    for nama, n, b, bw in [("Llama 3.1 8B bf16 @ H100 SXM 3,35 TB/s", L8B, 2, 3.35), ("  sama @ H200 4,8 TB/s", L8B, 2, 4.8),
                           ("  sama @ B200 8 TB/s", L8B, 2, 8.0), ("Llama 3.1 8B FP8 @ H100", L8B, 1, 3.35),
                           ("Llama 3.1 8B ±4,5 bit @ M5 Max 614 GB/s", L8B, 4.5 / 8, 0.614),
                           ("Qwen3-0.6B Q4_0 (berkas 428.970.080 B) @ laptop 76,8 GB/s", 428_970_080, 1, 0.0768),
                           ("SmolLM2-135M fp32 (538.060.032 B) @ laptop", 538_060_032, 1, 0.0768)]:
        print(f"  {nama:58s} {n * b / 1e9:6.2f} GB/token  → ≤ {batas_decode(n, b, bw):6.1f} token/dtk")
    print(f"  ridge point H100 bf16 = 989 TFLOPS / 3,35 TB/s = {989 / 3.35:.1f} FLOP/byte")
    print("\n== Roofline Llama 3.1 8B bf16 @ H100, konteks 2.000 token")
    for B in (1, 8, 32, 64, 128, 256):
        r = roofline(L8B, 2, 3.35, 989, B, 2000, KV8B)
        muat = "" if r["kv_GB"] + L8B * 2 / 1e9 <= 80 else "  (KV + bobot > 80 GB: tidak muat)"
        print(f"  B {B:3d}: KV {r['kv_GB']:6.2f} GB  TPOT {r['tpot_ms']:6.2f} ms  agregat {r['tok_s']:8.1f} token/dtk  intensitas {r['intensitas']:5.2f}{muat}")
    print("\n== Biaya per 1M token = H / (R · 3600 · u) · 10⁶")
    for H, R, u, cat in [(4.29, 6530, 0.6, "H100 Modal, roofline B=64 (perkiraan)"), (4.29, 6530, 0.2, "sama, utilisasi 20%"),
                         (4.29, 2785, 1.0, "H100, DeepSeek-V3 decode/GPU (LMSYS 2025-05-05)"), (2.0, 2785, 1.0, "harga asumsi $2/jam → klaim LMSYS $0,20"),
                         (7.49, 7583, 1.0, "B200 Modal × throughput GB200 (ilustrasi, chip beda)"), (4.0, 5000, 0.5, "soal kuis 4")]:
        print(f"  H ${H:5.2f}/jam  R {R:5d} token/dtk  u {u:4.0%}  → ${usd_per_1M(H, R, u):.4f}/1M   [{cat}]")
    print("\n== Titik impas self-host 24/7 vs API")
    for H, n, p in [(4.29, 1, 0.50), (4.29, 1, 0.75), (7.49, 8, 1.20), (4.29, 1, 0.525)]:
        tetap, v, tps = impas(H, n, p)
        print(f"  {n} GPU × ${H}/jam = ${tetap:,.2f}/bulan; API ${p}/1M → impas {v:,.0f} token/bulan = rata-rata {tps:,.1f} token/dtk")
    print("\n== Replika: Little + Erlang C (M/M/c; kedatangan Poisson, layanan eksponensial, router ideal)")
    S = 0.3 + 299 * 0.03
    print(f"  S = 0,3 + 299 × 0,03 = {S:.2f} dtk; beban λS = {20 * S:.1f} slot sibuk (λ 20/dtk)")
    for lam, s, slot, tgt in [(20, S, 64, 0.5), (5, S, 64, 0.5), (50, 4.0, 32, 0.2), (2, 30.0, 16, 1.0)]:
        r = replika(lam, s, slot, tgt)
        print(f"  λ {lam:3d}, S {s:5.2f}, {slot} slot, target p95 tunggu {tgt}: aturan 0,8 → {r['aturan']}, Erlang → {r['erlang_n']}"
              f" (C {r['C']:.6g}, p95 tunggu {r['p95_tunggu']:.4f} dtk, utilisasi {r['utilisasi']:.4f})")
    w3, c3, u3 = p95_tunggu(20, S, 3, 64)
    print(f"  N = 3 untuk λ 20: C {c3:.5f}, utilisasi {u3:.4f}, p95 tunggu {w3:.4f} dtk  → gagal target 0,5 dtk")
    print(f"  cek buku teks: C(2, 1) = {erlang_c(2, 1.0):.6f}; C(10, 8) = {erlang_c(10, 8.0):.5f}")
    print(f"  replika mati (λ 20, N 4, S {S:.2f}, deteksi 5 dtk): in-flight hilang ≈ λ/N·S = {20 / 4 * S:.2f}; gagal sebelum terdeteksi ≈ λ/N·T = {20 / 4 * 5:.0f}")
    print("\n== Gambar 39.5: rantai λ 20 → 4 GPU H100 → biaya per 1M token keluaran")
    gpu_jam = 4 * 4.29
    print(f"  4 × $4,29 = ${gpu_jam:.2f}/jam; token keluaran 20 × 300 = 6.000/dtk → ${gpu_jam / (6000 * 3600) * 1e6:.4f}/1M")
    print("\n== Cold start (perkiraan: ukuran bobot ÷ lebar pita sumber)")
    for gb, bw, src in [(140, 2.0, "NVMe (asumsi 2 GB/dtk)"), (140, 1.0, "jaringan (asumsi 1 GB/dtk)")]:
        print(f"  {gb} GB pada {src}: {gb / bw:.0f} dtk")
