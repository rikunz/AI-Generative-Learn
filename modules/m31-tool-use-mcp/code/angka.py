r"""Semua angka M31 yang dihitung, satu tempat.  [dijalankan] hitungan non-neural, tiktoken 0.14.0 (o200k_base), < 2 dtk.

Token di sini memakai tokenizer o200k_base sebagai PERKIRAAN. Tokenizer Claude dan Gemini berbeda dan tidak publik;
tagihan vendor bisa lebih besar (Opus 4.7 ke atas memakai ±1×–1,35× token untuk teks yang sama, R31 §15.1).
  1. token definisi tool (JSON ringkas): contoh deskripsi buruk vs baik dokumentasi Anthropic, tool llm_mini;
  2. biaya definisi tool: muat semua vs tool search vs cache (rumus §2.8), vektor uji lab-biaya-tool;
  3. berurutan vs paralel (rumus §2.3), vektor uji kuis dan latihan;
  4. token skill contoh per tingkat progressive disclosure, vektor uji lab-penjelajah-skill;
  5. potongan token hero (dicek ulang di browser oleh selftest dengan aset tok-modern).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".work" / "cache" / "tiktoken"))
sys.path.insert(0, str(ROOT / "project"))
import tiktoken  # noqa: E402

from llm_mini.tools import buat_registri  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
enc = tiktoken.get_encoding("o200k_base")
tok = lambda s: len(enc.encode(s))  # noqa: E731
ringkas = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))  # noqa: E731

# --- 1. token definisi tool -------------------------------------------------------------------------------------
BURUK = {"name": "get_stock_price", "description": "Gets the stock price for a ticker.",
         "input_schema": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}
BAIK = {"name": "get_stock_price",
        "description": "Retrieves the current stock price for a given ticker symbol. The ticker symbol must be a valid "
                       "symbol for a publicly traded company on a major US stock exchange like NYSE or NASDAQ. The tool "
                       "will return the latest trade price in USD. It should be used when the user asks about the current "
                       "or most recent price of a specific stock. It will not provide any other information about the "
                       "stock or company.",
        "input_schema": {"type": "object", "properties": {"ticker": {"type": "string",
                         "description": "The stock ticker symbol, e.g. AAPL for Apple Inc."}}, "required": ["ticker"]}}
defs = {"get_stock_price (buruk)": BURUK, "get_stock_price (baik)": BAIK}
for d in buat_registri().schemas():
    defs[d["name"] + " (llm_mini)"] = d
print("1) token definisi tool, o200k, JSON ringkas:")
for k, v in defs.items():
    print(f"   {k:28s} {tok(ringkas(v)):4d} token")


# --- 2. biaya definisi tool -------------------------------------------------------------------------------------
def biaya(N, s, h, harga, k=4, s_cari=500, n_nd=0, cache=(1.25, 0.05)):
    """T_statis = h + N·s ; T_cari = h + s_cari + (n_nd + k)·s ; biaya = T · harga / 1e6 (USD, input saja)."""
    if N == 0:
        return dict(T_statis=0, T_cari=0, hemat_pct=0.0, usd_statis=0.0, usd_cari=0.0, usd_cache_baca=0.0, impas=None)
    Ts, Tc = h + N * s, h + s_cari + (n_nd + k) * s
    return dict(T_statis=Ts, T_cari=Tc, hemat_pct=round(100 * (1 - Tc / Ts), 2), usd_statis=round(Ts * harga / 1e6, 6),
                usd_cari=round(Tc * harga / 1e6, 6), usd_cache_baca=round(Ts * harga * cache[1] / 1e6, 6),
                usd_cache_tulis=round(Ts * harga * cache[0] / 1e6, 6), impas=round(n_nd + k + s_cari / s, 2))


print("2) biaya definisi tool per permintaan (input saja):")
for nama, arg in [("58 tool MCP, Opus 5.6 $4", dict(N=58, s=948, h=285, harga=4.0)),
                  ("toolset kecil 5×300, Opus 5.6", dict(N=5, s=300, h=285, harga=4.0)),
                  ("katalog 200×400, GPT-6.3 Astra $8", dict(N=200, s=400, h=0, harga=8.0)),
                  ("50×500, GPT-6 Luna $0,10 (baca 0,1×)", dict(N=50, s=500, h=0, harga=0.10, cache=(1.25, 0.1))),
                  ("tanpa tool", dict(N=0, s=500, h=0, harga=4.0))]:
    print(f"   {nama:38s} {biaya(**arg)}")
for W in (1_000_000, 200_000, 32_768):
    print(f"   porsi jendela W={W}: 55.269 token = {100 * 55269 / W:.2f}%, 54.984 token = {100 * 54984 / W:.2f}%")
print(f"   kuis: 40 tool × 500 + 285 = {285 + 40 * 500} token = {100 * (285 + 40 * 500) / 200_000:.2f}% dari 200.000")
for N in (7, 8):
    print(f"   kuis: N={N}, s=250, s_cari=500, n_nd=2, k=3 → hemat {N * 250 - (500 + (2 + 3) * 250)} token")
print(f"   kuis: 55.269 token × $4/1e6 × 0,05 = ${55269 * 4 / 1e6 * 0.05:.4f}")


# --- 3. berurutan vs paralel ------------------------------------------------------------------------------------
def putaran(k, P, c, r, a):
    """k pemanggilan; P prompt awal; c token per tool call; r token per hasil; a jawaban akhir."""
    ber = dict(model=k + 1, masuk=(k + 1) * P + (c + r) * k * (k + 1) // 2, keluar=k * c + a)
    par = dict(model=2 if k else 1, masuk=(2 * P + k * (c + r)) if k else P, keluar=k * c + a)
    return ber, par


print("3) berurutan vs paralel:")
for v in [(3, 2000, 50, 300, 200), (1, 2000, 50, 300, 200), (5, 1000, 40, 200, 100), (10, 3000, 60, 500, 300),
          (4, 1000, 50, 250, 100), (2, 300, 40, 20, 30), (1, 300, 40, 20, 30)]:
    ber, par = putaran(*v)
    print(f"   k={v[0]:2d} P={v[1]} c={v[2]} r={v[3]} a={v[4]} | berurutan {ber} | paralel {par}")
print(f"   latensi k=3, t_model=1,5 dtk, t_tool=0,4/1,2/0,8 dtk: berurutan {4 * 1.5 + 0.4 + 1.2 + 0.8:.1f} dtk, "
      f"paralel {2 * 1.5 + 1.2:.1f} dtk")

# --- 4. token skill contoh --------------------------------------------------------------------------------------
SK = Path(__file__).parent / "skill_contoh" / "jawab-dunia-mini"
md = (SK / "SKILL.md").read_text(encoding="utf-8")
front, body = md.split("\n---\n", 1)
nama = next(x.split(":", 1)[1].strip() for x in front.splitlines() if x.startswith("name:"))
desk = next(x.split(":", 1)[1].strip() for x in front.splitlines() if x.startswith("description:"))
L1, L2 = tok(f"{nama}: {desk}"), tok(body)
L3 = tok((SK / "references" / "dunia.md").read_text(encoding="utf-8"))
kode, keluar = tok((SK / "scripts" / "cek_jawaban.py").read_text(encoding="utf-8")), tok("sah")
print(f"4) skill {nama}: metadata {L1}, badan SKILL.md {L2}, references/dunia.md {L3}, kode skrip {kode}, "
      f"keluaran skrip {keluar} token; SKILL.md utuh {tok(md)}; panjang description {len(desk)} karakter")
for N in (1, 10, 50):
    tahap = [L1 * N, L1 * N + L2, L1 * N + L2 + L3, L1 * N + L2 + L3 + keluar]
    naif = (L1 + L2 + L3 + kode) * N
    print(f"   N={N:2d}: tahap 0–3 = {tahap} | naif {naif} | hemat di tahap 3 {100 * (1 - tahap[3] / naif):.1f}%")

# --- 5. potongan token hero -------------------------------------------------------------------------------------
for s in ('{"name":"cari_fakta","arguments":{"nama":"dewi","atribut":"hewan"}}', "Hewan dewi adalah kucing."):
    ids = enc.encode(s)
    print(f"5) {len(ids)} token: {[enc.decode([i]) for i in ids]} ids={ids}")
