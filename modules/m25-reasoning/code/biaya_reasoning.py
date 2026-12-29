"""M25 · biaya_reasoning.py — biaya per tugas reasoning dan biaya loop agen, dengan snapshot harga bertanggal.

[dijalankan] Python 3.12, pustaka standar, < 1 detik.

Rumus (USD; harga per 1 juta token):
  C = ((N_in − N_cache)·P_in + N_cache·P_cache + (N_think + N_ans)·P_out) / 1e6
Thinking masuk tarif KELUARAN karena semua vendor besar menagihnya sebagai token keluaran.
Tarif konteks panjang: bila input melewati ambang vendor, SEMUA token permintaan memakai tarif 'long'
(OpenAI > 272.000 token input termasuk cached; Claude Haiku 5.5 > 100.000; xAI ≥ 200.000).

Snapshot harga 24 Des 2026 dari halaman harga resmi (riset R45/R25). Jumlah token thinking per level effort
di PRESET adalah angka ILUSTRATIF: vendor tidak menerbitkan jumlah token per level.
"""

HARGA = {  # USD per 1 juta token: (input, input ter-cache, keluaran, ambang, tarif long (in, cache, out)) — 24 Des 2026
    "gpt-6.3-astra": (8.0, 0.40, 40.0, 272_000, (16.0, 0.80, 60.0)),
    "gpt-6-luna": (0.10, 0.01, 0.50, 272_000, (0.20, 0.02, 0.75)),
    "claude-fable-5-2": (8.0, 0.20, 40.0, None, None),
    "claude-opus-5-6": (4.0, 0.20, 20.0, None, None),
    "claude-haiku-5-5": (0.10, 0.01, 0.50, 100_000, (0.50, 0.05, 2.50)),
    "deepseek-flash off-peak": (0.15, 0.003, 0.60, None, None),
}
PRESET = {"low": 2_000, "medium": 6_000, "high": 15_000, "xhigh": 30_000, "max": 60_000}  # ILUSTRATIF


def cost(inp, think, ans, pin, pout, cached=0, pcache=None):
    """Biaya satu panggilan dalam USD. cached = token input yang kena cache (dipotong ke inp)."""
    cached = min(cached, inp)
    pc = pin if pcache is None else pcache
    return ((inp - cached) * pin + cached * pc + (think + ans) * pout) / 1e6


def cost_model(model, inp, think, ans, cached=0):
    """Seperti cost(), memakai HARGA dan tarif konteks panjang (ambang eksklusif untuk model di tabel ini)."""
    pin, pc, pout, ambang, long = HARGA[model]
    if ambang is not None and inp > ambang:
        pin, pc, pout = long
    return cost(inp, think, ans, pin, pout, cached, pc)


def agent_loop(model, calls=30, ctx0=20_000, inc=6_000, think=3_000, ans=300, cache_frac=0.0):
    """Loop agen: panggilan ke-i (0-based) mengirim konteks ctx0 + inc·i; panggilan pertama tanpa cache."""
    total = 0.0
    for i in range(calls):
        inp = ctx0 + inc * i
        total += cost_model(model, inp, think, ans, cached=0 if i == 0 else cache_frac * inp)
    return total


if __name__ == "__main__":
    print("Contoh resmi Anthropic (Opus 5.5, $4/$20): 2.000 in + 3.000 thinking + 500 jawaban =",
          round(cost(2000, 3000, 500, 4, 20), 6), "USD; porsi thinking", round(cost(0, 3000, 0, 4, 20), 6))
    print("\nBiaya per tugas (input 5.000, jawaban 500, thinking per preset ILUSTRATIF):")
    print("level   " + "".join(f"{m:>26s}" for m in HARGA))
    for lv, think in PRESET.items():
        print(f"{lv:7s} " + "".join(f"{cost_model(m, 5000, think, 500):26.5f}" for m in HARGA))
    print("Astra max, 4.000 dari 5.000 input ter-cache:", round(cost_model("gpt-6.3-astra", 5000, 60_000, 500, cached=4000), 6))
    print("Astra: rasio max / low =", round(cost_model("gpt-6.3-astra", 5000, 60_000, 500) / cost_model("gpt-6.3-astra", 5000, 2_000, 500), 2))
    print("\nLoop agen Astra (30 panggilan, konteks 20.000 + 6.000/panggilan, 3.000 thinking + 300 jawaban):")
    no_cache = agent_loop("gpt-6.3-astra")
    with_cache = agent_loop("gpt-6.3-astra", cache_frac=0.9)
    print("  tanpa cache:", round(no_cache, 4), "USD | 90% input ter-cache:", round(with_cache, 4), "USD | hemat",
          f"{(1 - with_cache / no_cache) * 100:.1f}%")
    print("  total token input dikirim:", sum(20_000 + 6_000 * i for i in range(30)))
    print("  100 panggilan (konteks terakhir 614.000 > 272.000 → tarif long):", round(agent_loop("gpt-6.3-astra", calls=100), 2), "USD")
