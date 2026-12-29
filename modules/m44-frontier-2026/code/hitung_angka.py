"""hitung_angka.py — semua hitungan yang dikutip prosa M44, dari angka bersumber R44.

Tingkat verifikasi: [dijalankan] (Python 3.12, hanya pustaka standar).

Pemakaian (dari folder modules/m44-frontier-2026):
    python code/hitung_angka.py

Angka masukan berasal dari dokumen primer yang dikutip R44 (tanggal di komentar) dan dari aset
frontier-data (snapshot tier dan linimasa). Tidak ada angka hasil training di sini; perkiraan
compute 6·N·D adalah aturan praktis (milik M16), bukan pernyataan vendor.
"""
import json
import math
import statistics
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
teks = (ROOT / "assets" / "models" / "frontier-data.js").read_text(encoding="utf-8")
A = json.loads(teks[teks.index("= {") + 2: teks.rindex("};") + 1])


def judul(s):
    print(f"\n== {s}")


# 1. Log-perplexity OpenAI (22 Nov 2026) -> perplexity. Basis log tidak disebut OpenAI: asumsi nat.
judul("1. log-perplexity -> perplexity (asumsi nat) dan bit per token")
for L, nama in [(0.99, "GPT-3.5"), (0.91, "GPT-4"), (0.80, "< 0,8"), (0.76, "hasil matematika"), (0.70, "jendela 0,68-0,7")]:
    print(f"L={L:.2f} ({nama:<17}) PPL=e^L={math.exp(L):.4f}  bit/token={L / math.log(2):.4f}  (bila basis 2: 2^L={2 ** L:.4f})")
print(f"penurunan L 0,99->0,76 relatif: {(0.99 - 0.76) / 0.99:.4f}; penurunan PPL: 1-e^-0,23 = {1 - math.exp(-0.23):.4f}")

# 2. Loss (OpenAI) vs AECI (Anthropic, 4 Des 2026)
judul("2. loss vs AECI")
pts = {"GPT-4o": (0.904, 127), "o1": (0.904, 142.5), "o3": (0.902, 149), "GPT-4.5": (0.876, 137)}
for a, b in [("GPT-4o", "o1"), ("o1", "o3"), ("GPT-4o", "o3"), ("o3", "GPT-4.5")]:
    (la, ea), (lb, eb) = pts[a], pts[b]
    print(f"{a} -> {b}: dL = {lb - la:+.3f}, dAECI = {eb - ea:+.1f}")

# 3. MoE sangat jarang (laporan teknis / config; R17-R20, R44 §2.3)
judul("3. rasio parameter aktif, FLOPs forward per token ~ 2*N_aktif")
for nama, tot, akt in [("DeepSeek-V4-Pro", 1600, 49), ("DeepSeek-V4-Flash", 284, 13), ("Kimi K3", 2800, 104),
                       ("gpt-oss-120b", 116.8, 5.1), ("Qwen4-35B-A3B", 35, 3)]:
    print(f"{nama:<18} aktif/total={akt / tot:.4%}  2N={2 * akt * 1e9:.3g}  padat seukuran total = {tot / akt:.2f}x")
for nama, k, E in [("Kimi K3", 16, 896), ("Qwen4-35B-A3B", 8, 256), ("DeepSeek-V4-Pro", 6, 384)]:
    print(f"expert routed {nama}: {k}/{E} = {k / E:.4%}")

# 4. Perkiraan compute pretraining C ~ 6*N_aktif*D (aturan praktis M16; BUKAN pernyataan vendor)
judul("4. perkiraan compute 6ND")
for nama, N, D in [("DeepSeek-V4-Pro", 49e9, 33e12), ("DeepSeek-V4-Flash", 13e9, 32e12), ("DeepSeek-V3", 37e9, 14.8e12)]:
    C = 6 * N * D
    print(f"{nama:<18} C = 6 x {N:.3g} x {D:.3g} = {C:.4g} FLOPs = {C / 1e26:.4f} x 1e26")
gpuh = 2.788e6                                   # GPU-jam H800 run resmi V3 (laporan V3)
print(f"biaya sewa V3 = {gpuh:.4g} x US$2 = US${gpuh * 2 / 1e6:.3f} juta")
print(f"FLOP/s efektif per GPU (cek kewajaran) = {6 * 37e9 * 14.8e12 / (gpuh * 3600):.4g}")

# 5. Tier: harga dari snapshot_tier (halaman harga resmi, 24 Des 2026)
judul("5. harga campuran 3:1 dan rasio harga")
T = {b["id_api"]: b for b in A["snapshot_tier"]["baris"]}
for b in A["snapshot_tier"]["baris"]:
    p = (3 * b["harga_input"] + b["harga_output"]) / 4
    print(f"{b['id_api']:<18} in {b['harga_input']:<5} out {b['harga_output']:<5} campuran {p:.4g}  log10 = {math.log10(p):+.4f}")
for a, b in [("gpt-6.3-astra", "gpt-6-luna"), ("claude-fable-5-2", "claude-haiku-5-5"), ("gemini-4-carbon", "gemini-helium"),
             ("deepseek-v4-pro", "deepseek-flash"), ("gpt-6.3-astra", "claude-opus-5-6")]:
    print(f"rasio harga input {a}:{b} = {T[a]['harga_input'] / T[b]['harga_input']:.4g}")
print(f"log10(80) = {math.log10(80):.4f}")


# 6. Peluang menang dari rating Arena (Bradley-Terry skala Elo; M40)
def pwin(ra, rb):
    return 1 / (1 + 10 ** (-(ra - rb) / 400))


judul("6. peluang menang Arena (text_style_control, 23 Des 2026)")
for a, b, ra, rb in [("Astra", "Luna", 1552.14, 1440.56), ("Fable 5.2", "Haiku 5.5", 1505.33, 1423.69),
                     ("Kimi K3 (Max)", "GPT-5.6 Sol (xHigh)", 1487.73, 1485.26), ("Terra", "Sol", 1474.53, 1465.33),
                     ("Carbon", "Helium", 1528.27, 1496.56)]:
    print(f"P({a} > {b}) = {pwin(ra, rb):.4f}  (selisih {ra - rb:.2f})")

# 7. Token per tugas tersirat (hanya kutipan prosa; ARC Prize & AA tidak dibundel)
judul("7. biaya per tugas vs harga per token (aturan praktis: biaya didominasi output)")
luna, astra = 0.062, 0.660                       # ARC-AGI-2 effort max, US$/tugas (ARC Prize, lewat R25)
print(f"rasio biaya per tugas Astra/Luna = {astra / luna:.2f}; rasio harga output = {40 / 0.5:.0f}")
print(f"rasio token tersirat Luna/Astra = ({luna}/{astra}) / (0.5/40) = {(luna / astra) / (0.5 / 40):.2f}")
for nama, usd, out in [("GPT-6.3 Astra (max)", 8.71, 40), ("Claude Opus 5.6 (max)", 11.54, 20)]:   # AA v5.1.1, lewat R40
    print(f"{nama}: US${usd}/tugas / US${out} per 1M output = {usd / out * 1e6:,.0f} token output-setara")
print(f"rasio Opus/Astra = {(11.54 / 20) / (8.71 / 40):.2f}")

# 8. Laju frontier
judul("8. laju frontier")
L = A["linimasa_rilis"]["baris"]
for awal, akhir in [("2025-01-01", "2025-12-31"), ("2026-07-01", "2026-12-24")]:
    tgl = sorted({b["tanggal"] for b in L if b["vendor"] in ("OpenAI", "Anthropic", "Google") and b["jenis"] == "tertutup" and awal <= b["tanggal"] <= akhir})
    d = [date.fromisoformat(t) for t in tgl]
    jeda = [(y - x).days for x, y in zip(d, d[1:])]
    print(f"{awal}..{akhir}: {len(tgl)} tanggal rilis unik, median jeda {statistics.median(jeda)} hari, jeda {sorted(jeda)}")
print(f"16/6 = {16 / 6:.2f}x lebih rapat")
print(f"METR: penggandaan 3,61 bulan -> per tahun 2^(12/3,61) = {2 ** (12 / 3.61):.2f}x (CI 2,08-4,94 -> {2 ** (12 / 4.94):.2f}x-{2 ** (12 / 2.08):.1f}x)")
print(f"time horizon GPT-6 Astra p50 2.416 menit = {2416 / 60:.1f} jam; CI 792 menit = {792 / 60:.1f} jam s.d. 158.701 menit = {158701 / 1440:.1f} hari")
print(f"ECI garis depan tertutup GPT-5 150,00 (2025-08-07) -> Opus 5.6 174,70 (2026-12-21): +{174.70 - 150.00:.2f} dalam {(date(2026, 12, 21) - date(2025, 8, 7)).days} hari")
print(f"Kimi K3.1 Pro (2026-10-23) vs GPT-5.5 Pro (2026-04-23): {(date(2026, 10, 23) - date(2026, 4, 23)).days} hari = {(date(2026, 10, 23) - date(2026, 4, 23)).days / 30.44:.1f} bulan")
print(f"ARC-AGI-3 Opus 5.6: Provider Adapter 100,0 - Standard 86,6 = {100.0 - 86.6:.1f} poin")
