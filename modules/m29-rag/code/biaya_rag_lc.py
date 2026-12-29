# -*- coding: utf-8 -*-
"""[dijalankan] Biaya RAG vs seluruh korpus di konteks panjang ber-cache: tabel, titik impas Q* dan D* (M29, < 1 detik).

Harga: research/data/R29-rag.json -> harga_snapshot (USD per 1 juta token, halaman harga resmi, 24 Des 2026).
Rumus (R29 §2.9), notasi per pertanyaan: instruksi s, pertanyaan q, jawaban a, k chunk x c token, korpus D token.
  RAG: prompt = s + q + k c;  biaya = indeks (D x p_e, sekali) + Q [(s + q + k c) p_in + a p_out]
  LC : pertanyaan pertama (s + D) p_w + q p_in + a p_out; berikutnya (s + D) p_r + q p_in + a p_out (cache hangat)
  Tarif konteks panjang dipakai untuk SELURUH token permintaan bila prompt melewati ambang model.
Logika yang sama dipakai lab-rag-vs-panjang (labs.js); selftest halaman memeriksa angka di bawah.

Jalankan dari folder modul:  ../../.work/venv/Scripts/python.exe code/biaya_rag_lc.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
H = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))["harga_snapshot"]["model"]
S, QQ, A, K, C, PE = 500, 50, 300, 5, 400, 0.02


def tarif(m: str, prompt: int) -> dict:
    """Harga per token untuk satu permintaan; p_w = harga tulis cache singkat, atau p_in bila cache implisit saja."""
    h = H[m]
    if h.get("ambang_konteks_panjang") and prompt > h["ambang_konteks_panjang"]:
        h = dict(h, **h["panjang"])
    w = h.get("cache_tulis_5m", h.get("cache_tulis_30m", h["input"]))
    return {"in": h["input"] / 1e6, "w": w / 1e6, "r": h["cache_baca"] / 1e6, "out": h["output"] / 1e6}


def rag(m, Q, D):
    p = tarif(m, S + QQ + K * C)
    per = (S + QQ + K * C) * p["in"] + A * p["out"]
    return D * PE / 1e6 + Q * per, per


def lc(m, Q, D, hangat=1.0):
    p = tarif(m, S + D + QQ)
    first = (S + D) * p["w"] + QQ * p["in"] + A * p["out"]
    warm = (S + D) * p["r"] + QQ * p["in"] + A * p["out"]
    return first + (Q - 1) * (hangat * warm + (1 - hangat) * first), warm, first


def q_impas(m, D):
    """Bilangan bulat terkecil Q dengan biaya LC < biaya RAG; None bila LC tidak pernah lebih murah."""
    for Q in range(1, 100_001):
        if lc(m, Q, D)[0] < rag(m, Q, D)[0]:
            return Q
    return None


print("model               D        RAG/tanya   LC hangat   LC pertama   Q*      total 100 tanya RAG / LC")
for m, D in [("claude-sonnet-5-6", 20_000), ("claude-sonnet-5-6", 50_000), ("claude-sonnet-5-6", 800_000),
             ("claude-haiku-5-5", 20_000), ("claude-haiku-5-5", 200_000), ("gpt-6.2-sol", 800_000), ("gemini-4-neon", 20_000)]:
    tr, per = rag(m, 100, D)
    tl, warm, first = lc(m, 100, D)
    qs = q_impas(m, D)
    print(f"{m:<19} {D:>8,}  {per:.6f}    {warm:.6f}    {first:.6f}     {str(qs) if qs else 'tidak':<7} {tr:.4f} / {tl:.4f}")

# Q* bentuk tertutup (suku q dan a saling hapus): Q* = floor(X) + 1
m, D = "claude-sonnet-5-6", 20_000
p = tarif(m, S + D + QQ)
X = ((S + D) * (p["w"] - p["r"]) - D * PE / 1e6) / ((S + K * C) * p["in"] - (S + D) * p["r"])
print(f"Q* bentuk tertutup Sonnet 5.6, D = 20.000: X = {X:.4f} -> Q* = {math.floor(X) + 1} (brute force {q_impas(m, D)})")
for m in ("claude-sonnet-5-6", "claude-haiku-5-5", "gpt-6.2-sol", "gemini-4-neon", "claude-fable-5-2"):
    h = H[m]
    print(f"D* {m}: k c p_in / p_r = {K * C * h['input'] / h['cache_baca']:,.0f} token")
for lam, ttl in ((2, 5 / 60), (12, 5 / 60), (60, 5 / 60), (2, 1.0)):
    print(f"peluang cache hangat: lambda {lam}/jam, TTL {ttl * 60:.0f} menit -> {1 - math.exp(-lam * ttl):.4f}")
for D in (90_000, 110_000):
    print(f"Haiku 5.5, D = {D:,}: LC pertanyaan pertama = {lc('claude-haiku-5-5', 1, D)[2]:.6f} USD")
