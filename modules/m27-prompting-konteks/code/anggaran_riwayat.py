"""Anggaran context window satu permintaan agent, dan pertumbuhan token riwayat percakapan.

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] (Python 3.12, tanpa dependensi).
Batas jendela dan token tool tersembunyi: snapshot dokumentasi resmi 24 Des 2026 (riset R27 §5.1, §5.3).
Angka system prompt, riwayat, thinking, dan keluaran di skenario adalah ASUMSI contoh, bukan data vendor.

Persamaan anggaran (satu permintaan):
    S + T_tool + H + D  +  R_think + O  <=  W        sisa untuk dokumen: D_max = W - S - T_tool - H - R_think - O
Pertumbuhan riwayat tanpa compaction (giliran t mengirim ulang semua giliran sebelumnya):
    I_t = S + (t - 1)(u + a) + u          sum_{t=1..n} I_t = n (S + u) + (u + a) n (n - 1) / 2  = O(n^2)
Dengan ringkasan tiap m giliran (riwayat diganti ringkasan s token), n = K m:
    sum I_t = K m (S + u) + s m (K - 1) + (u + a) K m (m - 1) / 2   = O(n m)

Jalankan:  python code/anggaran_riwayat.py
"""
from __future__ import annotations

PRESET = {  # window, input maks, ambang tarif panjang, system prompt tool tersembunyi (Anthropic, tool_choice auto/none)
    "claude-opus-5-6":  dict(window=1_000_000, max_in=None,    long_thr=None,    tool_sys=285),
    "claude-haiku-5-5": dict(window=1_000_000, max_in=None,    long_thr=100_000, tool_sys=286),
    "gpt-6.3-astra":    dict(window=1_050_000, max_in=922_000, long_thr=272_000, tool_sys=0),
    "gemini-4-carbon":  dict(window=1_048_576, max_in=None,    long_thr=None,    tool_sys=0),
    "qwen2.5-0.5b":     dict(window=32_768,    max_in=None,    long_thr=None,    tool_sys=0),
    "stories260k":      dict(window=512,       max_in=None,    long_thr=None,    tool_sys=0),
}
BASH, TEXT_EDITOR = 325, 974   # token tool bawaan Anthropic (Claude 4.7 ke atas), resmi 24 Des 2026


def budget(model, system, n_tools, tok_per_tool, builtin, turns, tok_per_turn, docs, thinking, output):
    p = PRESET[model]
    tools = p["tool_sys"] + builtin + n_tools * tok_per_tool if (n_tools or builtin) else 0
    history = turns * tok_per_turn
    inp = system + tools + history + docs
    used = inp + thinking + output
    warn = []
    if p["max_in"] and inp > p["max_in"]:
        warn.append("input melebihi batas input")
    if used > p["window"]:
        warn.append("melebihi context window")
    if p["long_thr"] and inp > p["long_thr"]:
        warn.append("tarif konteks panjang")
    return dict(model=model, tools=tools, history=history, input=inp, terpakai=used, sisa=p["window"] - used,
                persen_tools=round(100 * tools / p["window"], 2), persen_riwayat=round(100 * history / p["window"], 2),
                peringatan=warn)


def growth(S, u, a, n, m=None, s=0, c=None, w=None):
    """Token input per giliran; m/s = ringkasan tiap m giliran berukuran s token;
    c/w = pengali baca/tulis untuk cache append-only (tanpa compaction)."""
    I, hist, summ = [], 0, 0
    for t in range(1, n + 1):
        I.append(S + summ + hist + u)
        hist += u + a
        if m and t % m == 0:
            summ, hist = s, 0
    eff = None
    if c is not None:   # baca awalan giliran sebelumnya (c), tulis bagian yang baru (w)
        eff = w * I[0] + sum(c * I[t - 1] + w * (I[t] - I[t - 1]) for t in range(1, n))
    return dict(last=I[-1], total=sum(I), maks=max(I), eff_cache=None if eff is None else round(eff, 1))


if __name__ == "__main__":
    # tiga baris pertama = cuplikan di halaman modul (bagian Compaction)
    print(growth(5000, 200, 800, 50))
    print(growth(5000, 200, 800, 50, c=0.1, w=1.25))
    print(growth(5000, 200, 800, 50, m=10, s=1500))
    kasus = [
        budget("claude-opus-5-6", 3000, 58, 948, BASH + TEXT_EDITOR, 30, 3250, 0, 32000, 8000),
        budget("gpt-6.3-astra", 3000, 58, 948, 0, 30, 3250, 120_000, 32000, 8000),
        budget("claude-haiku-5-5", 2000, 10, 500, 0, 20, 1500, 60_000, 0, 4000),
        budget("claude-haiku-5-5", 2000, 10, 500, 0, 20, 1500, 63_000, 0, 4000),
        budget("qwen2.5-0.5b", 1000, 10, 500, 0, 10, 1500, 0, 0, 1000),
        budget("stories260k", 100, 0, 0, 0, 0, 0, 300, 0, 112),
        budget("stories260k", 100, 0, 0, 0, 0, 0, 301, 0, 112),
        budget("qwen2.5-0.5b", 3000, 58, 948, 0, 30, 3250, 0, 32000, 8000),   # agent coding di jendela 32.768
    ]
    for k in kasus:
        print(k)
    tools_hist = kasus[0]["tools"] + kasus[0]["history"]
    print("tool + riwayat agent coding =", tools_hist, "; rasio terhadap thinking + keluaran =", round(tools_hist / 40000, 2))
    print("kuis4 sisa dokumen =", 1_000_000 - (60_000 + 4_000 + 120_000 + 32_000 + 16_000))
    g50 = growth(5000, 200, 800, 50)
    print("S5000 u200 a800 n50          ", g50, "| rumus tertutup", 50 * (5000 + 200) + (200 + 800) * 50 * 49 // 2)
    print("  + cache c0.1 w1.25         ", growth(5000, 200, 800, 50, c=0.1, w=1.25))
    print("  ringkas m10 s1500          ", growth(5000, 200, 800, 50, m=10, s=1500),
          "| rumus", 5 * 10 * 5200 + 1500 * 10 * 4 + 1000 * 5 * 10 * 9 // 2)
    print("S5000 u200 a800 n100         ", growth(5000, 200, 800, 100))
    print("  ringkas m10 s1500 n100     ", growth(5000, 200, 800, 100, m=10, s=1500))
    print("kuis3: S2000 u100 a400 n10   ", growth(2000, 100, 400, 10))
