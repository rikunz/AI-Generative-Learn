"""Kalkulator biaya prompt caching: n permintaan dengan awalan stabil P token, dengan dan tanpa cache.

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] (Python 3.12, tanpa dependensi).
Harga: snapshot dokumentasi resmi vendor yang dibaca 24 Des 2026 (riset R27 §5.2, sidecar `harga_cache`).
Harga berubah; selalu cek halaman harga vendor sebelum memakai angka ini untuk keputusan.

Rumus (semua permintaan datang di dalam masa berlaku cache):
    tanpa  = n (P + q) p_in + n o p_out
    dengan = [w + (n - 1) c] P p_in + n q p_in + n o p_out
    titik impas bagian awalan: w + (n - 1) c < n  <=>  n > (w - c) / (1 - c)
Bila setiap permintaan datang sesudah cache kedaluwarsa, setiap permintaan menulis ulang: dengan = n w P p_in + ...

Jalankan:  python code/caching_biaya.py
"""
from __future__ import annotations

# USD per 1 juta token, tarif Standard. w = pengali tulis relatif harga input, c = pengali baca.
HARGA_CACHE = {
    "_tanggal": "2026-12-24",
    "_sumber": "platform.claude.com prompt-caching & pricing; developers.openai.com pricing & prompt-caching; "
               "ai.google.dev gemini-api pricing & caching; api-docs.deepseek.com (via R25)",
    "claude-fable-5-2":  {"p_in": 8.0,  "p_out": 40.0, "w": {"5m": 1.25, "1h": 2.0}, "c": 0.025, "min_tok": 512},
    "claude-opus-5-6":   {"p_in": 4.0,  "p_out": 20.0, "w": {"5m": 1.25, "1h": 2.0}, "c": 0.05,  "min_tok": 512},
    "claude-sonnet-5-6": {"p_in": 2.0,  "p_out": 10.0, "w": {"5m": 1.25, "1h": 2.0}, "c": 0.05,  "min_tok": 512},
    "claude-haiku-5-5":  {"p_in": 0.10, "p_out": 0.50, "w": {"5m": 1.25, "1h": 2.0}, "c": 0.10,  "min_tok": 512,
                          "long_thr": 100_000, "p_in_long": 0.50, "p_out_long": 2.50},
    "gpt-6.3-astra":     {"p_in": 8.0,  "p_out": 40.0, "w": {"30m": 1.25, "12h": 2.5}, "c": 0.05, "min_tok": 1024,
                          "long_thr": 272_000, "p_in_long": 16.0, "p_out_long": 60.0},
    "gpt-6-luna":        {"p_in": 0.10, "p_out": 0.50, "w": {"30m": 1.25, "12h": 2.5}, "c": 0.10, "min_tok": 1024},
    # Gemini 4: caching implisit saja; tanpa biaya tulis sampai 11 Jan 2027 (w = 1), mulai 12 Jan 2027 w = 1,25.
    "gemini-4-carbon":   {"p_in": 4.0,  "p_out": 20.0, "w": {"implisit": 1.0}, "c": 0.05, "min_tok": 4096},
    # DeepSeek: cache disk otomatis, tanpa tarif tulis; angka dari R25 (tidak dibuka ulang di R27).
    "deepseek-flash":    {"p_in": 0.15, "p_out": 0.60, "w": {"otomatis": 1.0}, "c": 0.02, "min_tok": 0},
}


def cost_cache(P, q, o, n, p_in, p_out, w, c, ttl_ok=True):
    """Biaya n permintaan (USD). P awalan stabil, q sufiks baru, o keluaran (token per permintaan);
    p_in/p_out harga per 1 juta token; w/c pengali tulis/baca. ttl_ok=False: tiap permintaan menulis ulang.
    Return (tanpa, dengan, hemat_persen)."""
    tanpa = (n * (P + q) * p_in + n * o * p_out) / 1e6
    if ttl_ok:
        dengan = (w * P * p_in + (n - 1) * c * P * p_in + n * q * p_in + n * o * p_out) / 1e6
    else:
        dengan = (n * w * P * p_in + n * q * p_in + n * o * p_out) / 1e6
    return round(tanpa, 6), round(dengan, 6), round(100 * (1 - dengan / tanpa), 2)


def breakeven(w, c):
    """n minimum (kontinu) agar bagian awalan dengan cache lebih murah: n > (w - c)/(1 - c)."""
    return (w - c) / (1 - c)


def model_cost(model, ttl, P=50_000, q=500, o=800, n=20, ttl_ok=True):
    m = HARGA_CACHE[model]
    return cost_cache(P, q, o, n, m["p_in"], m["p_out"], m["w"][ttl], m["c"], ttl_ok)


if __name__ == "__main__":
    # tiga baris pertama = cuplikan di halaman modul (bagian Prompt caching)
    print(cost_cache(50_000, 500, 800, 20, 4, 20, 1.25, 0.05))                 # Opus 5.6, 5 menit
    print(cost_cache(50_000, 500, 800, 20, 4, 20, 1.25, 0.05, ttl_ok=False))   # tiap kali lewat TTL
    print(round(breakeven(2.0, 0.1), 4), round(breakeven(2.5, 0.05), 4))
    print("harga per", HARGA_CACHE["_tanggal"])
    print("opus56_P50k_q500_o800_n20_5m       ", model_cost("claude-opus-5-6", "5m"))
    print("opus56_tiap_permintaan_lewat_TTL   ", model_cost("claude-opus-5-6", "5m", ttl_ok=False))
    print("opus56_1h                          ", model_cost("claude-opus-5-6", "1h"))
    print("astra_30m                          ", model_cost("gpt-6.3-astra", "30m"))
    print("luna_30m                           ", model_cost("gpt-6-luna", "30m"))
    print("carbon_implisit                    ", model_cost("gemini-4-carbon", "implisit"))
    print("fable52_5m                         ", model_cost("claude-fable-5-2", "5m"))
    print("deepseek_flash                     ", model_cost("deepseek-flash", "otomatis"))
    print("breakeven w1.25 c0.1 = %.4f | w1.25 c0.05 = %.4f | w2 c0.1 = %.4f | w2.5 c0.05 = %.4f"
          % (breakeven(1.25, 0.1), breakeven(1.25, 0.05), breakeven(2, 0.1), breakeven(2.5, 0.05)))
    print("cek dokumen OpenAI: 1 tulis + 1 baca = %.2f x ; 1 tulis + 9 baca = %.2f x" % (1.25 + 0.1, 1.25 + 9 * 0.1))
    # bagian awalan saja, kuis 1: (1,25 + 19 x 0,05) x 50.000 x $4/1M
    print("kuis1 bagian awalan dengan cache = $%.4f ; tanpa = $%.4f" % ((1.25 + 19 * 0.05) * 50_000 * 4 / 1e6, 20 * 50_000 * 4 / 1e6))
    # system prompt 3.000 token x 50 giliran (Opus 5.6): satu tulis 1,25x + 49 baca 0,05x, dalam token-setara
    eq = 1.25 * 3000 + 49 * 0.05 * 3000
    print("system 3000 x 50 giliran: tanpa cache 150000 token; dengan cache %.0f token-setara (%.1f%%)" % (eq, 100 * eq / 150_000))
    # miskonsepsi compaction: kirim ulang 100.000 token ter-cache (0,05x) vs tulis ringkasan 20.000 token (1,25x)
    print("cache 100000 x 0.05 = %.0f token-setara ; ringkasan 20000 x 1.25 = %.0f token-setara" % (100_000 * 0.05, 20_000 * 1.25))
    # tarif Long OpenAI (kuis 5): 280.000 input (> 272.000) + 2.000 keluaran, semua pada tarif Long $16/$60
    print("astra 280000 in + 2000 out (Long) = $%.2f" % (280_000 * 16 / 1e6 + 2_000 * 60 / 1e6))
    # biaya ilustratif optimasi prompt: 10 putaran x 8 kandidat + 1 prompt awal = 81 kandidat, dinilai pada 200 contoh dev;
    # tiap panggilan 1.000 token input (800 = prompt kandidat, sama untuk semua contoh; 200 = contoh) + 100 token keluaran
    calls = 81 * 200
    for name, pi, po in [("gpt-6-luna", 0.10, 0.50), ("claude-opus-5-6", 4.0, 20.0)]:
        print(f"optimasi {name}: {calls} panggilan, tanpa cache ${calls * (1000 * pi + 100 * po) / 1e6:.2f}")
    per_kandidat = (1.25 + 199 * 0.05) * 800 * 4 / 1e6 + 200 * 200 * 4 / 1e6 + 200 * 100 * 20 / 1e6   # Opus, prompt kandidat di-cache
    print(f"optimasi claude-opus-5-6 dengan cache awalan kandidat (5 menit): ${81 * per_kandidat:.2f}")
