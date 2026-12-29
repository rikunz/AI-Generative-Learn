"""Semua angka turunan yang dipakai prosa M32, dihitung ulang dari rumus dan dari sidecar riset.

[dijalankan] Hanya pustaka standar. Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/angka_m32.py
Sumber data: research/data/R32-agent.json (sidecar riset R32, 24 Des 2026).
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIDECAR = json.loads((ROOT / "research" / "data" / "R32-agent.json").read_text(encoding="utf-8"))


def judul(t: str) -> None:
    print("\n== " + t)


# ---------------------------------------------------------------- 1. token kumulatif
judul("1. Token masukan kumulatif tanpa compaction")


def masuk_putaran(i: int, S: int, u: int, a: int, o: int) -> int:
    """in_i = S + u + (i-1)(a+o)"""
    return S + u + (i - 1) * (a + o)


def total_masuk(n: int, S: int, u: int, a: int, o: int) -> int:
    """n(S+u) + (a+o) n(n-1)/2"""
    return n * (S + u) + (a + o) * n * (n - 1) // 2


S, u, a, o = 3000, 200, 250, 1500
for n in (10, 30, 100):
    brute = sum(masuk_putaran(i, S, u, a, o) for i in range(1, n + 1))
    assert brute == total_masuk(n, S, u, a, o)
    print(f"n={n:>3}: total masukan {total_masuk(n, S, u, a, o):>9,}  putaran terakhir {masuk_putaran(n, S, u, a, o):>7,}  total keluaran {n * a:>6,}")
i = 1
while masuk_putaran(i, S, u, a, o) <= 200_000:
    i += 1
print(f"jendela 200.000 terlewati pada putaran {i} (masukan {masuk_putaran(i, S, u, a, o):,}; putaran {i-1}: {masuk_putaran(i-1, S, u, a, o):,})")
j = 1
while masuk_putaran(j, S, u, a, o) <= 1_000_000:
    j += 1
print(f"jendela 1.000.000 terlewati pada putaran {j}; total masukan s.d. putaran {j-1}: {total_masuk(j - 1, S, u, a, o):,}")
# perkiraan kasar prompt caching: prefix permintaan sebelumnya dibaca 0,1x, bagian baru 1x
n = 30
setara = masuk_putaran(1, S, u, a, o) + sum(0.1 * masuk_putaran(k - 1, S, u, a, o) + (a + o) for k in range(2, n + 1))
print(f"cache kasar n=30: setara {setara:,.0f} token harga penuh; {total_masuk(n, S, u, a, o) / setara:.2f}x lebih murah")
print(f"satu pemanggilan 3.200 token vs agent 30 putaran: {total_masuk(30, S, u, a, o) / 3200:.1f}x token masukan")
print(f"langkah agentik berbatas 5 putaran di dalam alur kerja: paling banyak {total_masuk(5, S, u, a, o):,} token masukan")
for r in SIDECAR["token_kumulatif"]["rows"]:
    assert total_masuk(r["n"], r["S"], r["u"], r["a"], r["o"]) == r["total_input"]
    assert masuk_putaran(r["n"], r["S"], r["u"], r["a"], r["o"]) == r["input_putaran_terakhir"]
print("cocok dengan sidecar token_kumulatif:", len(SIDECAR["token_kumulatif"]["rows"]), "baris")
print("Gambar 32.2, tiga putaran pertama:", [masuk_putaran(k, S, u, a, o) for k in (1, 2, 3)])
print("kuis: S+u=2000, a+o=1000, n=10 ->", total_masuk(10, 2000, 0, 1000, 0))
# memori: simpan path/ringkasan 40 token alih-alih hasil tool 1.500 token (asumsi desain)
t_path = total_masuk(30, S, u, a, 40)
print(f"o = 40 (path + ringkasan) vs o = 1.500, 30 putaran: {t_path:,} vs {total_masuk(30, S, u, a, o):,} token -> {total_masuk(30, S, u, a, o) / t_path:.2f}x lebih sedikit")

# ---------------------------------------------------------------- 2. p^n
judul("2. Keandalan berantai p^n")
for p in (0.9, 0.95, 0.98, 0.99, 0.999):
    print(f"p={p}: " + "  ".join(f"n={n}: {p ** n:.6g}" for n in (3, 10, 12, 50, 100, 1000)))
for T in (0.5, 0.8):
    print(f"p untuk target {T}: " + "  ".join(f"n={n}: {T ** (1 / n):.6f}" for n in (10, 20, 100, 1000)))
print(f"aproksimasi e^(-n(1-p)) n=100 p=0.99: {math.exp(-1):.4f} (eksak {0.99 ** 100:.4f})")
print(f"n(1-p) untuk 50%: ln 2 = {math.log(2):.4f}")

# ---------------------------------------------------------------- 3. verifikasi
judul("3. Verifikasi dengan deteksi d dan r percobaan ulang")


def rumus(p, n, d, r, v=0.0):
    q = (1 - p) * d
    Ssum = sum(q ** k for k in range(r + 1))
    c, e, h = p * Ssum, (1 - p) * (1 - d) * Ssum, q ** (r + 1)
    ok = c ** n
    calls = Ssum * (n if h == 0 else (1 - (1 - h) ** n) / h)
    return dict(c=c, e=e, h=h, P_berhasil=ok, P_salah_diam=(1 - h) ** n - ok, P_berhenti=1 - (1 - h) ** n,
                E_panggilan=calls, E_biaya=calls * (1 + (v if d > 0 else 0)))


for p, d in ((0.99, 0.9), (0.95, 0.8), (0.9, 0.5), (0.9, 0.8)):
    print(f"p'={p}+(1-{p})*{d}*{p} = {p + (1 - p) * d * p:.6g}")
print(f"0.99891^100 = {0.99891 ** 100:.4f}")
# dekomposisi: satu langkah besar p = 0,9 vs 10 langkah kecil p = 0,99 (tanpa / dengan verifikasi d = 0,9, r = 1)
print(f"dekomposisi: 1 langkah 0,9 | 10 x 0,99 tanpa verifikasi {0.99 ** 10:.6f} | dengan verifikasi {(0.99 + 0.01 * 0.9 * 0.99) ** 10:.6f}")
# interval kepercayaan 95% satu skor benchmark (aproksimasi normal), n = 500 tugas, skor 70%
print(f"CI 95% skor 0,70 pada 500 tugas: +/- {1.96 * math.sqrt(0.7 * 0.3 / 500):.4f}")
for row in SIDECAR["vektor_uji_keandalan"]["rows"]:
    f = rumus(row["p"], row["n"], row["d"], row["r"], row["v"])
    assert abs(f["c"] + f["e"] + f["h"] - 1) < 1e-12
    assert abs(f["P_berhasil"] - row["P_berhasil"]) < 5e-7 and abs(f["E_panggilan"] - row["E_panggilan"]) < 5e-6
    print(f"p={row['p']} n={row['n']} d={row['d']} r={row['r']}: berhasil {f['P_berhasil']:.4f} salah-diam {f['P_salah_diam']:.4f} "
          f"berhenti {f['P_berhenti']:.5f} E[panggilan] {f['E_panggilan']:.2f} E[biaya] {f['E_biaya']:.2f} c={f['c']:.6f}")
# latihan 2: d agar P(berhasil)=0,9 pada p=0,99 n=100 r=1
c_target = 0.9 ** (1 / 100)
d_need = (c_target / 0.99 - 1) / 0.01
print(f"latihan: c target {c_target:.6f} -> d = {d_need:.4f}; cek {rumus(0.99, 100, d_need, 1)['P_berhasil']:.6f}")
print(f"tambahan panggilan p=0.9 d=1 r=3 n=10: {rumus(0.9, 10, 1, 3)['E_panggilan'] / 10 - 1:.2%}")

# ---------------------------------------------------------------- 4. half-life Ord dan pass^k
judul("4. Model laju gagal konstan (Ord 2025) dan pass^k")
for q in (0.8, 0.9, 0.99):
    print(f"T{int(q * 100)}/T50 = ln(1/{q})/ln 2 = {math.log(1 / q) / math.log(2):.4f}")
for T50 in (60, 2400):
    print(f"T50 = {T50} menit -> p per menit = 2^(-1/{T50}) = {2 ** (-1 / T50):.6f}")
print(f"kuis T50=10 jam -> T80 = {10 * math.log(1.25) / math.log(2):.2f} jam")
print(f"pass^8 seragam 0.61: {0.61 ** 8:.4f}; dua tugas (1,0 dan 0,22): pass^1 {(1 + 0.22) / 2:.2f} pass^8 {(1 + 0.22 ** 8) / 2:.4f}")
print(f"pass^3 untuk p=0,8: {0.8 ** 3:.3f}; pass@3: {1 - 0.2 ** 3:.3f}")

# ---------------------------------------------------------------- 5. injeksi sebagai p^n
judul("5. Peluang minimal satu injeksi berhasil, ASR 1% per dokumen")
for N in (10, 100, 300, 1000):
    print(f"N={N:>5}: 1 - 0.99^N = {1 - 0.99 ** N:.5f}; harapan sukses {N * 0.01:.1f}")

# ---------------------------------------------------------------- 6. graf keadaan (DP eksak)
judul("6. Graf keadaan agent: DP eksak (putaran dihitung saat masuk Bertindak)")


def dp(trans: dict, T: int):
    dist = {("rencana", 0): 1.0}
    p_done = p_lim = e_t = 0.0
    for _ in range(100_000):
        if sum(dist.values()) < 1e-13:
            break
        nd: dict = {}
        for (s, t), m in dist.items():
            for s2, q in trans.get(s, {}).items():
                if not q:
                    continue
                if s2 == "selesai":
                    p_done += m * q
                    e_t += m * q * t
                    continue
                t2 = t + (1 if s2 == "bertindak" else 0)
                if t2 > T:
                    p_lim += m * q
                    continue
                nd[(s2, t2)] = nd.get((s2, t2), 0.0) + m * q
        dist = nd
    return p_done, p_lim, (e_t / p_done if p_done > 0 else float("nan"))


for row in SIDECAR["vektor_uji_graf"]["rows"]:
    pd_, pl, et = dp(row["transisi"], row["T"])
    assert abs(pd_ - row["P_selesai"]) < 5e-7
    print(f"{row['label']:<36} P(selesai) {pd_:.6f}  P(batas) {pl:.6f}  E[putaran|selesai] {et:.4f}")
G = lambda oa, dn, rp: {"rencana": {"bertindak": 1}, "bertindak": {"mengamati": 1}, "mengamati": {"memeriksa": 1 - oa, "bertindak": oa},
                        "memeriksa": {"selesai": dn, "rencana": rp, "bertindak": max(0.0, 1 - dn - rp)}}
for T in (1, 5, 20, 50):
    pd_, pl, et = dp(G(0.4, 0.3, 0.2), T)
    print(f"default T={T:<3} P(selesai) {pd_:.6f}  P(batas) {pl:.6f}  E[putaran|selesai] {et:.4f}")
for oa in (0.8, 0.85, 0.95):
    pd_, pl, et = dp(G(oa, 0.3, 0.2), 10)
    print(f"Mengamati->Bertindak {oa} T=10: P(selesai) {pd_:.6f}  P(batas) {pl:.6f}  E {et:.4f}")

# ---------------------------------------------------------------- 7. METR time horizon
judul("7. Data METR TH1.1 (sidecar, CC BY 4.0) dan seri Q4 2026")
th = SIDECAR["time_horizon_th11"]
rows = th["rows"]
pts = [r for r in rows if r["frontier"] and r["rilis"] >= "2023-01-01" and r["p50_menit"] <= 960]
d0 = date.fromisoformat(pts[0]["rilis"])
xs = [(date.fromisoformat(r["rilis"]) - d0).days for r in pts]
ys = [math.log2(r["p50_menit"]) for r in pts]
mx, my = statistics.fmean(xs), statistics.fmean(ys)
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
print(f"{len(pts)} titik frontier sejak 2023 dengan p50 <= 960 menit: {', '.join(r['model'] for r in pts)}")
print(f"OLS log2(p50) ~ hari: kemiringan {slope:.6f}/hari -> doubling {1 / slope:.2f} hari (METR from_2023_on {th['doubling_hari']['from_2023_on']})")
over = [r for r in rows if r["p50_menit"] > 960]
print("di atas 16 jam:", [(r["model"], r["p50_menit"], round(r["p50_menit"] / 60, 2)) for r in over])
since = [r for r in rows if r["rilis"] >= "2023-01-01"]
rat = sorted((r["p80_menit"] / r["p50_menit"], r["model"]) for r in since)
print(f"rasio p80/p50 untuk {len(since)} model sejak 2023: median {statistics.median(v for v, _ in rat):.3f}, min {rat[0][0]:.3f} ({rat[0][1]}), maks {rat[-1][0]:.3f} ({rat[-1][1]})")
print(f"fit logistik: T80/T50 = 2^(-ln4/b1); rasio 0,189 -> ln4/b1 = {-math.log2(0.189):.3f} -> b1 = {math.log(4) / -math.log2(0.189):.3f}")
for k in ("gpt_4", "claude_3_7_sonnet_inspect", "gpt_5_2025_08_07_inspect", "claude_opus_4_6_inspect", "claude_mythos_preview_early_inspect"):
    r = next(x for x in rows if x["kunci"] == k)
    lo, hi = r["p50_ci95"]
    print(f"  {r['model']:<32} {r['rilis']}  p50 {r['p50_menit']:>8} menit = {r['p50_menit'] / 60:6.2f} jam  CI {lo}-{hi} menit = {lo / 60:.1f}-{hi / 60:.1f} jam")
q4 = SIDECAR["time_horizon_q4_2026"]
for r in q4["rows"]:
    if r["model"] in ("GPT-6 Astra", "Claude Opus 5.5", "GPT-5"):
        lo, hi = r["ci95"]
        print(f"  Q4 {r['model']:<16} p50 {r['p50_menit']} menit = {r['p50_menit'] / 60:.2f} jam, CI {lo / 60:.1f}-{hi / 60:.1f} jam")
tr = q4["tren"]
dd = tr["doubling_months"] * 365.25 / 12
k = math.log2(12000 / tr["horizon_minutes_to"])
t_end = date.fromisoformat(tr["to"]) + timedelta(days=round(k * dd))
span = (date.fromisoformat(tr["to"]) - date.fromisoformat(tr["from"])).days
print(f"doubling Q4: {tr['doubling_months']} bulan = {dd:.1f} hari; cek dari dua titik tren: {span / math.log2(tr['horizon_minutes_to'] / tr['horizon_minutes_from']):.1f} hari")
print(f"ekstrapolasi naif 1643,2 -> 12.000 menit: {k:.3f} kali lipat x {dd:.1f} hari = {k * dd:.0f} hari -> {t_end}")

# ---------------------------------------------------------------- 8. jejak agent
judul("8. Jejak agent: konteks_masuk dihitung ulang dari S + u + jumlah(a + o)")
for tr_ in SIDECAR["jejak_agent"]["rows"]:
    ctx = tr_["token_sistem_dan_tool"] + tr_["token_tugas"]
    got = []
    for pt in tr_["putaran"]:
        got.append(ctx)
        ctx += pt["token_asisten"] + pt["token_hasil"]
    exp = [pt["konteks_masuk"] for pt in tr_["putaran"]]
    assert got == exp and ctx == tr_["konteks_akhir"], tr_["id"]
    print(f"{tr_['id']}: {len(got)} putaran, konteks {got} -> akhir {ctx}; total masukan {sum(got):,}")
print("\nSemua pemeriksaan lolos.")
