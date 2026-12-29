"""Uji project/llm_mini/cost.py terhadap vektor uji R45 (§7, sidecar vektor_uji).  [dijalankan, pytest < 2 detik]

Pemakaian (dari root proyek):
    .work\\venv\\Scripts\\python.exe -m pytest -q modules\\m45-ekonomi-model\\code\\test_cost.py

Tabel harga dan vektor uji dibaca dari aset kursus assets/models/harga-snapshot.js (salinan sidecar riset), jadi uji
tidak bergantung pada folder research/. Disalin orchestrator ke project/tests/ bila diperlukan (berkas uji tidak
tercantum di OWNERSHIP).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import cost  # noqa: E402

ASET = ROOT / "assets" / "models" / "harga-snapshot.js"
_teks = ASET.read_text(encoding="utf-8")
DATA = json.loads(_teks[_teks.index("= {") + 2: _teks.rindex("};") + 1])
T = cost.muat_tabel(ASET)
V = DATA["vektor_uji"]
TOL = 1e-6  # USD


def _panggil(v):
    mid = v["model"].split(" ")[0]
    kw = dict(v["masukan"])
    mode = kw.pop("mode", "standard")
    latar = kw.pop("latar", None)
    return cost.biaya_permintaan(T[mid], mode=mode, latar=latar, **kw).total


@pytest.mark.parametrize("v", V["biaya_permintaan"], ids=lambda v: f"{v['kasus']}|{v['model']}|{sum(v['masukan'].get(k, 0) for k in ('n_baru', 'n_cache'))}")
def test_vektor_biaya_permintaan(v):
    assert abs(_panggil(v) - v["usd"]) < TOL


@pytest.mark.parametrize("v", V["biaya_harapan"], ids=lambda v: f"c{v['c']}-s{v['s']}-k{v['k']}-v{v['v']}")
def test_vektor_biaya_harapan(v):
    h = cost.biaya_per_tugas(v["c"], v["s"], v["k"], v["v"])
    assert abs(h["usd_per_berhasil"] - v["usd_per_berhasil"]) < 1e-4
    if "p_berhasil" in v:
        assert abs(h["p_berhasil"] - v["p_berhasil"]) < 1e-3 and abs(h["e_percobaan"] - v["e_percobaan"]) < 1e-3


@pytest.mark.parametrize("v", V["routing"], ids=lambda v: v.get("pola", "routing") + f"-{v.get('p', v.get('eskalasi'))}-{v['r']}")
def test_vektor_routing(v):
    h = cost.biaya_kaskade(v["eskalasi"], v["r"], v["verif"]) if v.get("pola") == "kaskade" else cost.hemat_routing(v["p"], v["r"], v["router"])
    assert abs(h["hemat"] - v["hemat"]) < 1e-9 and abs(h["biaya_relatif"] - v["biaya_relatif"]) < 1e-9


def test_vektor_impas():
    kasus = [(4.29, 1, 0.20, 6529, 0.0), (4.29, 1, 0.20, 6529, 4000.0), (4.29, 8, 0.2625, 22282, 0.0), (4.29, 8, 16.0, 22282, 0.0)]
    for (hj, ng, api, tok, ops), v in zip(kasus, V["impas"]):
        h = cost.impas_host(hj, ng, api, tok, 0.6, ops)
        assert abs(h["biaya_tetap_bulan"] - v["biaya_tetap_bulan"]) < 0.01
        assert abs(h["volume_impas_tok"] / 1e6 - v["volume_impas_juta_tok"]) < 0.1
        assert abs(h["kapasitas_tok"] / 1e6 - v["kapasitas_juta_tok"]) < 0.1
        assert abs(h["utilisasi_impas"] - v["utilisasi_impas"]) < 1e-4 and h["mungkin"] == v["mungkin"]
    for v in V["biaya_per_1M_host"]:
        assert abs(cost.biaya_host_per_1M(v["harga_jam"], v["n_gpu"], v["tok_s"], v["u"]) - v["usd"]) < 1e-4


def test_lab_penjelajah_dan_pengubah():
    B = dict(n_baru=5000, n_cache=45000, n_think=8000, n_jawab=1000)
    r = cost.biaya_permintaan(T["claude-opus-5-6"], **B)
    assert (round(r.masukan, 6), round(r.cache, 6), round(r.keluaran, 6)) == (0.02, 0.009, 0.18)
    assert abs(cost.biaya_permintaan(T["claude-opus-5-6"], geo=1.1, **B).total - 0.2299) < TOL
    assert abs(cost.biaya_permintaan(T["gpt-6.3-astra"], latar="2h", **B).total - 0.2926) < TOL
    assert abs(cost.biaya_permintaan(T["claude-opus-5-6"], n_baru=0, n_tulis=50000, n_jawab=1000).total - 0.27) < TOL
    assert abs(cost.biaya_permintaan(T["claude-fable-5-2"], mode="fast", **B).total - 0.818) < TOL
    assert abs(cost.biaya_permintaan(T["deepseek-flash"], n_baru=2000, n_think=300, n_jawab=500, mode="offpeak").total - 0.00078) < TOL
    assert abs(cost.biaya_permintaan(T["claude-sonnet-5-6"], n_baru=2000, n_think=300, n_jawab=500, mode="batch").total - 0.006) < TOL


def test_tulis_cache_tanpa_tarif_terpisah_ditagih_input():
    # DeepSeek dan xAI tidak punya tarif tulis; Gemini 4 tanpa premi sampai 11 Jan 2027 → tarif input biasa
    for mid in ("deepseek-flash", "grok-4.7", "gemini-4-carbon"):
        a = cost.biaya_permintaan(T[mid], n_baru=10000).total
        b = cost.biaya_permintaan(T[mid], n_baru=0, n_tulis=10000).total
        assert abs(a - b) < 1e-12
    # Anthropic TTL panjang = 2× input, OpenAI TTL panjang = 2,5× input (100.000 token: di bawah ambang 272K)
    assert abs(cost.biaya_permintaan(T["claude-opus-5-6"], n_baru=0, n_tulis=100_000, ttl="panjang").total - 0.8) < 1e-9
    assert abs(cost.biaya_permintaan(T["gpt-6.3-astra"], n_baru=0, n_tulis=100_000, ttl="panjang").total - 2.0) < 1e-9
    # di atas ambang, tulis cache OpenAI ikut tarif Long (TTL panjang $40/1M)
    assert abs(cost.biaya_permintaan(T["gpt-6.3-astra"], n_baru=0, n_tulis=300_000, ttl="panjang").total - 12.0) < 1e-9


def test_ambang_eksklusif_vs_inklusif():
    assert cost.biaya_permintaan(T["gpt-6.3-astra"], n_baru=272000).tarif == "short"
    assert cost.biaya_permintaan(T["gpt-6.3-astra"], n_baru=200000, n_cache=72001).tarif == "long"  # cache ikut dihitung
    assert cost.biaya_permintaan(T["claude-haiku-5-5"], n_baru=100000).tarif == "short"
    assert cost.biaya_permintaan(T["claude-haiku-5-5"], n_baru=99000, n_tulis=1001).tarif == "long"  # tulis ikut dihitung
    assert cost.biaya_permintaan(T["grok-4.7"], n_baru=199999).tarif == "short"
    assert cost.biaya_permintaan(T["grok-4.7"], n_baru=200000).tarif == "long"   # ≥ 200.000
    assert cost.biaya_permintaan(T["claude-opus-5-6"], n_baru=900000).tarif == "short"  # tanpa tebing


def test_permukaan_biaya_dan_pangkas():
    P = DATA["permukaan"]
    for mid, per_effort in P["usd"].items():
        for e, baris in per_effort.items():
            for L, exp in zip(P["konteks"], baris):
                got = cost.biaya_permintaan(T[mid], n_baru=L, n_think=P["effort"][e], n_jawab=P["jawaban"]).total
                assert abs(got - exp) < TOL, (mid, e, L)
    a, b = (cost.biaya_permintaan(T["gpt-6.3-astra"], n_baru=n, n_think=4000, n_jawab=1000).total for n in (280000, 270000))
    assert (round(a, 6), round(b, 6), round(1 - b / a, 4)) == (4.78, 2.36, V["pangkas_konteks"]["hemat"])


def test_mode_tidak_tersedia_dan_masukan_salah():
    for mid, mode in (("deepseek-flash", "batch"), ("claude-sonnet-5-6", "fast"), ("gpt-6.3-astra", "offpeak"), ("grok-4.7", "batch")):
        with pytest.raises(ValueError):
            cost.biaya_permintaan(T[mid], n_baru=1000, mode=mode)
    with pytest.raises(ValueError):
        cost.biaya_permintaan(T["claude-opus-5-6"], n_baru=1000, latar="2h")
    with pytest.raises(ValueError):
        cost.biaya_permintaan(T["gpt-6.3-astra"], n_baru=1000, mode="batch", latar="2h")
    with pytest.raises(ValueError):
        cost.biaya_per_tugas(0.01, 0.0)


def test_tokenizer_routing_tak_sempurna_dan_stub():
    assert [round(cost.harga_setara_tokenizer(h, 0.30), 6) for h in (4, 20, 8, 40)] == [5.2, 26.0, 10.4, 52.0]
    assert cost.harga_campuran(8, 40) == 16 and abs(cost.harga_campuran(1.25, 10) - 3.4375) < 1e-12
    for a, mutu, biaya in ((1.0, 0.9190, 0.0668), (0.9, 0.9085, 0.0745), (0.7, 0.8859, 0.0895)):  # Monte Carlo R45 §4.4
        h = cost.routing_tak_sempurna(0.7, 20, a)
        assert abs(h["mutu"] - mutu) < 0.002 and abs(h["biaya_relatif"] * 0.20 - biaya) < 0.0005
    # pemanggilan gaya stub orchestrator tetap sah (field tambahan berdefault)
    m = cost.HargaModel("stub", 1.0, 5.0, 0.1, 1.25, 272000, False)
    assert abs(cost.biaya_permintaan(m, n_baru=1000, n_jawab=100).total - 0.0015) < 1e-12


def test_muat_tabel_sidecar_sama_dengan_aset():
    sidecar = ROOT / "research" / "data" / "R45-ekonomi-model.json"
    if not sidecar.exists():
        pytest.skip("sidecar riset tidak ada (kursus didistribusikan tanpa research/)")
    S = cost.muat_tabel(sidecar)
    assert S.keys() == T.keys() and all(S[k] == T[k] for k in T)
    assert sum(m.inklusif for m in T.values()) == 1 and T["grok-4.7"].inklusif
