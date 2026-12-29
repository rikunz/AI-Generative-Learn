r"""Kalkulator biaya LLM API: per permintaan, per tugas, routing, kaskade, dan impas host sendiri.

Pemilik: M45 Ekonomi & pemilihan model · rancangan: research/R45-ekonomi-model.md §3.2, §4.1, §11.
Tingkat verifikasi: [dijalankan] — uji: modules/m45-ekonomi-model/code/test_cost.py (27 vektor riset, < 1 detik).
Hanya pustaka standar Python (json, dataclasses, pathlib). Tidak membaca jam sistem dan tidak mengambil harga dari
internet: tabel harga adalah DATA bertanggal (assets/models/harga-snapshot.js, dibaca 24 Des 2026).

Antarmuka stub orchestrator (Fase 0B) dipertahankan apa adanya karena dipakai M46: field pertama ``HargaModel``
(``nama``, ``input_per_1M``, ``output_per_1M``, ``cache_baca_per_1M``, ``cache_tulis_per_1M``, ``ambang``,
``inklusif=True``) serta signature ``biaya_permintaan``, ``biaya_per_tugas``, dan ``impas_host``. Field tambahan
diletakkan di belakang dengan nilai default, sehingga pemanggilan gaya stub tetap sah.

Aturan tagihan yang diterapkan (halaman harga resmi, 24 Des 2026):
1. Total input untuk ambang konteks = input baru + cache read + cache write.
2. Lewat ambang → SEMUA token permintaan ditagih tarif tinggi (``long``), bukan hanya token di atas ambang.
   OpenAI (> 272.000) dan Claude Haiku 5.5 (> 100.000) memakai ">", xAI (≥ 200.000) memakai "≥" (``inklusif``).
   Default stub ``inklusif=True`` dipertahankan; ``muat_tabel`` mengisinya dari kolom ``ambang_inklusif``.
3. Token thinking ditagih sebagai output.
4. Token tulis cache: tarif tulis vendor (Anthropic 1,25× / 2×, OpenAI 1,25× / 2,5× harga input). Bila vendor tidak
   punya tarif tulis terpisah (nilai None atau 0, mis. DeepSeek, xAI, Gemini 4 sebelum 12 Jan 2027), token itu ditagih
   tarif input biasa: ia tetap token input, hanya tanpa premi.
5. Pengali mode berlaku untuk semua kategori token: batch (×0,5), cepat (×2 OpenAI/Anthropic, ×1,8 Priority Google),
   off-peak DeepSeek (×0,5), jendela latar OpenAI (2h ×0,7, 8h ×0,6), residensi lewat ``geo`` (mis. 1,1).

>>> m = HargaModel("contoh", 4.0, 20.0, cache_baca_per_1M=0.2, cache_tulis_per_1M=5.0)
>>> r = biaya_permintaan(m, n_baru=5000, n_cache=45000, n_think=8000, n_jawab=1000)
>>> round(r.total, 6), round(r.porsi_keluaran, 4)
(0.209, 0.8612)
>>> round(biaya_per_tugas(0.01, 0.3)["usd_per_berhasil"], 5)
0.03333
>>> round(hemat_routing(0.7, 20)["hemat"], 3)
0.665
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

M = 1_000_000  # harga ditulis per 1 juta token


@dataclass
class HargaModel:
    """Satu baris tabel harga (USD per 1 juta token, tarif Standard di bawah ambang)."""

    nama: str
    input_per_1M: float
    output_per_1M: float
    cache_baca_per_1M: float | None = None
    cache_tulis_per_1M: float | None = None      # tulis cache TTL pendek (Anthropic 5 menit, OpenAI 30 menit)
    ambang: int | None = None                    # ambang tarif konteks panjang (token input total)
    inklusif: bool = True                        # True: lewat bila N >= ambang (xAI); False: N > ambang
    # --- tambahan M45 (default aman) ---
    cache_tulis_panjang_per_1M: float | None = None  # TTL panjang (Anthropic 1 jam, OpenAI 12 jam)
    long: dict | None = None                     # tarif di atas ambang: p_in, p_cache, p_out, (p_w1, p_w2)
    batch: float | None = None                   # pengali Batch API (0,5) atau None bila tidak tersedia
    fast: float | None = None                    # pengali mode cepat / Priority (2,0 atau 1,8)
    latar: dict | None = None                    # pengali jendela latar OpenAI {"2h": 0.7, "8h": 0.6}
    offpeak: dict | None = None                  # tarif off-peak eksplisit DeepSeek {"p_in", "p_cache", "p_out"}
    vendor: str = ""
    konteks: int | None = None                   # jendela konteks resmi (None = belum diverifikasi)
    url: str = ""
    tanggal_baca: str = ""

    # alias nama kolom sidecar riset (p_in, p_out, p_cache) agar kode contoh di halaman terbaca
    @property
    def p_in(self) -> float:
        return self.input_per_1M

    @property
    def p_out(self) -> float:
        return self.output_per_1M

    @property
    def p_cache(self) -> float:
        return self.cache_baca_per_1M or 0.0


@dataclass
class RincianBiaya:
    """Biaya satu permintaan per komponen (USD, sebelum pengali) + pengali mode. ``total`` = jumlah × pengali."""

    model: str
    tarif: str          # "short" | "long"
    masukan: float
    cache: float
    tulis: float
    keluaran: float     # thinking + jawaban
    pengali: float
    thinking: float = 0.0

    @property
    def dasar(self) -> float:
        return self.masukan + self.cache + self.tulis + self.keluaran

    @property
    def total(self) -> float:
        return self.dasar * self.pengali

    @property
    def porsi_keluaran(self) -> float:
        return self.keluaran / self.dasar if self.dasar else 0.0


def _baris_ke_model(r: dict) -> HargaModel:
    return HargaModel(
        nama=r["id"], input_per_1M=r["p_in"], output_per_1M=r["p_out"], cache_baca_per_1M=r.get("p_cache"),
        cache_tulis_per_1M=r.get("p_w1"), ambang=r.get("ambang"), inklusif=bool(r.get("ambang_inklusif")),
        cache_tulis_panjang_per_1M=r.get("p_w2"), long=r.get("long"), batch=r.get("batch"), fast=r.get("fast"),
        latar=r.get("latar"), offpeak=r.get("offpeak"), vendor=r.get("vendor", ""), konteks=r.get("konteks"),
        url=r.get("url", ""), tanggal_baca=r.get("tanggal_baca", ""),
    )


def muat_tabel(sumber) -> dict[str, HargaModel]:
    """Muat tabel harga → {id: HargaModel}.

    ``sumber`` boleh berupa: path aset ``assets/models/harga-snapshot.js``, path JSON sidecar riset
    (kunci ``harga_snapshot``), path JSON berisi daftar baris atau ``{"model": [...]}``, atau objek Python setara.
    """
    if isinstance(sumber, (str, Path)):
        teks = Path(sumber).read_text(encoding="utf-8")
        if str(sumber).endswith(".js"):  # aset kursus: ... = {JSON};
            teks = teks[teks.index("= {") + 2: teks.rindex("};") + 1]
        d = json.loads(teks)
    else:
        d = sumber
    if isinstance(d, dict):
        rows = d["harga_snapshot"]["model"] if "harga_snapshot" in d else d["model"]
    else:
        rows = d
    return {r["id"]: _baris_ke_model(r) for r in rows}


def _lewat(m: HargaModel, total_in: int) -> bool:
    if m.ambang is None:
        return False
    return total_in >= m.ambang if m.inklusif else total_in > m.ambang


def biaya_permintaan(m, n_baru, n_cache=0, n_tulis=0, n_think=0, n_jawab=0, mode="standard", ttl="pendek", latar=None, geo=1.0):
    """Biaya satu permintaan API.

    Args:
        m: ``HargaModel``.
        n_baru, n_cache, n_tulis: token input baru, cache read, dan cache write (int).
        n_think, n_jawab: token thinking dan jawaban (keduanya ditagih tarif output).
        mode: "standard" | "batch" | "fast" | "offpeak". Mode yang tidak tersedia → ``ValueError``.
        ttl: "pendek" | "panjang" (tarif tulis cache).
        latar: None | "2h" | "8h" (jendela latar OpenAI; hanya dengan mode "standard").
        geo: pengali residensi data (1,0 = tanpa; Anthropic ``inference_geo`` us dan OpenAI regional = 1,1).

    Returns:
        ``RincianBiaya`` (USD per komponen; ``.total`` sudah memuat pengali).
    """
    if ttl not in ("pendek", "panjang"):
        raise ValueError(f"ttl harus 'pendek' atau 'panjang', bukan {ttl!r}")
    total_in = n_baru + n_cache + n_tulis
    lewat = _lewat(m, total_in)
    p_in, p_cache, p_out = m.input_per_1M, m.cache_baca_per_1M or 0.0, m.output_per_1M
    p_w = m.cache_tulis_per_1M if ttl == "pendek" else m.cache_tulis_panjang_per_1M
    if lewat:  # SEMUA token permintaan ikut tarif tinggi
        L = m.long or {}
        if "p_in" not in L or "p_out" not in L:
            raise ValueError(f"{m.nama}: ambang ada tetapi tarif long tidak lengkap")
        p_in, p_out = L["p_in"], L["p_out"]
        p_cache = L.get("p_cache", p_cache)
        p_w = L.get("p_w1" if ttl == "pendek" else "p_w2")  # None → tarif input long
    if not p_w:  # vendor tanpa tarif tulis terpisah: token tulis = token input biasa
        p_w = p_in
    k = float(geo)
    if mode == "batch":
        if not m.batch:
            raise ValueError(f"{m.nama}: mode batch tidak tercantum di tabel harga")
        k *= m.batch
    elif mode == "fast":
        if not m.fast:
            raise ValueError(f"{m.nama}: mode cepat tidak tercantum di tabel harga")
        k *= m.fast
    elif mode == "offpeak":
        if not m.offpeak:
            raise ValueError(f"{m.nama}: tarif off-peak tidak ada")
        k *= m.offpeak["p_in"] / m.input_per_1M
    elif mode != "standard":
        raise ValueError(f"mode tidak dikenal: {mode!r}")
    if latar:
        if mode != "standard":
            raise ValueError("jendela latar hanya untuk mode standard")
        if not m.latar or latar not in m.latar:
            raise ValueError(f"{m.nama}: jendela latar {latar!r} tidak tersedia")
        k *= m.latar[latar]
    return RincianBiaya(
        model=m.nama, tarif="long" if lewat else "short",
        masukan=n_baru * p_in / M, cache=n_cache * p_cache / M, tulis=n_tulis * p_w / M,
        keluaran=(n_think + n_jawab) * p_out / M, pengali=k, thinking=n_think * p_out / M,
    )


def biaya_per_tugas(biaya_percobaan, s, k=None, biaya_verifikasi=0.0):
    """Biaya harapan per tugas yang berhasil, bila percobaan independen diulang sampai berhasil.

    Banyak percobaan K ~ Geometrik(s): E[K] = 1/s, sehingga biaya per keberhasilan = (c + v)/s.
    Dengan batas k percobaan: P(berhasil) = 1 − (1 − s)^k dan E[K] = P(berhasil)/s per tugas yang dimulai;
    biaya per keberhasilan tetap (c + v)/s karena tugas yang gagal total ikut dibayar.

    Returns:
        dict ``usd_per_berhasil``, ``p_berhasil``, ``e_percobaan`` (per tugas dimulai), ``usd_per_tugas_dimulai``.
    """
    if not 0 < s <= 1:
        raise ValueError("s harus di (0, 1]")
    c = biaya_percobaan + biaya_verifikasi
    if k is None:
        return {"usd_per_berhasil": c / s, "p_berhasil": 1.0, "e_percobaan": 1 / s, "usd_per_tugas_dimulai": c / s}
    if k < 1:
        raise ValueError("k minimal 1")
    p_ok = 1 - (1 - s) ** k
    e = p_ok / s
    return {"usd_per_berhasil": c * e / p_ok, "p_berhasil": p_ok, "e_percobaan": e, "usd_per_tugas_dimulai": c * e}


def harga_setara_tokenizer(harga, x):
    """Harga per "teks setara" bila tokenizer menghasilkan x (mis. 0,30) lebih banyak token untuk teks yang sama."""
    return harga * (1 + x)


def harga_campuran(p_in, p_out, rasio_in=3, rasio_out=1):
    """Harga campuran per 1 juta token, konvensi 3 : 1 (Epoch, Artificial Analysis): (3·input + output)/4."""
    return (rasio_in * p_in + rasio_out * p_out) / (rasio_in + rasio_out)


def hemat_routing(p, r, biaya_router=0.0):
    """Routing dengan router sempurna: porsi p ke tier r kali lebih murah; biaya tier atas = 1.

    biaya_relatif = p/r + (1 − p) + biaya_router; hemat = 1 − biaya_relatif = p(1 − 1/r) − biaya_router.
    """
    rel = p / r + (1 - p) + biaya_router
    return {"biaya_relatif": rel, "hemat": 1 - rel}


def routing_tak_sempurna(p, r, akurasi_router, acc_hemat=(0.95, 0.40), acc_atas=(0.98, 0.85), biaya_router=0.0):
    """Nilai harapan routing dengan router yang benar dengan peluang ``akurasi_router`` (simetris).

    acc_hemat / acc_atas = (akurasi pada tugas mudah, akurasi pada tugas sulit) untuk tier hemat / tier atas.
    Default mengikuti simulasi R45 §2.8 (0,95/0,40 dan 0,98/0,85).
    """
    a = akurasi_router
    ke_hemat = p * a + (1 - p) * (1 - a)
    rel = ke_hemat / r + (1 - ke_hemat) + biaya_router
    mutu = (p * a * acc_hemat[0] + p * (1 - a) * acc_atas[0]
            + (1 - p) * (1 - a) * acc_hemat[1] + (1 - p) * a * acc_atas[1])
    return {"biaya_relatif": rel, "hemat": 1 - rel, "mutu": mutu, "porsi_ke_hemat": ke_hemat}


def biaya_kaskade(q_eskalasi, r, biaya_verifikasi=0.0):
    """Kaskade: semua permintaan dicoba di tier hemat (1/r), fraksi q yang gagal verifikasi dieskalasi (biaya 1)."""
    rel = 1 / r + biaya_verifikasi + q_eskalasi
    return {"biaya_relatif": rel, "hemat": 1 - rel}


def biaya_host_per_1M(harga_jam, n_gpu, tok_s, u):
    """Biaya sendiri per 1 juta token = n_gpu · harga_jam / (tok_s · 3600 · u) · 10⁶."""
    return n_gpu * harga_jam / (tok_s * 3600 * u) * M


def impas_host(harga_jam, n_gpu, api_per_1M, tok_s, u_maks=0.6, ops_bulan=0.0, jam_bulan=730.0):
    """Titik impas host sendiri vs API untuk satu unit server.

    Biaya tetap F = n_gpu · harga_jam · jam_bulan + ops_bulan; volume impas V* = F / (api_per_1M / 10⁶).
    Layak hanya bila V* ≤ kapasitas = tok_s · 3600 · jam_bulan · u_maks.

    Returns:
        dict ``biaya_tetap_bulan``, ``volume_impas_tok``, ``kapasitas_tok``, ``utilisasi_impas``, ``mungkin``.
    """
    F = harga_jam * n_gpu * jam_bulan + ops_bulan
    V = F / (api_per_1M / M)
    penuh = tok_s * 3600 * jam_bulan
    return {"biaya_tetap_bulan": F, "volume_impas_tok": V, "kapasitas_tok": penuh * u_maks,
            "utilisasi_impas": V / penuh, "mungkin": V <= penuh * u_maks}


def _demo() -> None:  # python project/llm_mini/cost.py
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    aset = Path(__file__).resolve().parents[2] / "assets" / "models" / "harga-snapshot.js"
    T = muat_tabel(aset)
    print(f"{len(T)} model dari {aset.name}; tanggal baca {T['claude-opus-5-6'].tanggal_baca}")
    B = dict(n_baru=5_000, n_cache=45_000, n_think=8_000, n_jawab=1_000)
    for mid in ("claude-opus-5-6", "gpt-6.3-astra", "claude-haiku-5-5", "deepseek-flash"):
        r = biaya_permintaan(T[mid], **B)
        print(f"contoh B {mid:<17} ${r.total:.6f}  keluaran {100 * r.porsi_keluaran:.1f}%  tarif {r.tarif}")
    for n in (272_000, 272_001):
        r = biaya_permintaan(T["gpt-6.3-astra"], n_baru=n, n_think=4_000, n_jawab=1_000)
        print(f"tebing Astra {n:,} token input: ${r.total:.6f} ({r.tarif})")
    print("per tugas A/B:", round(biaya_per_tugas(0.05, 0.9)["usd_per_berhasil"], 5), round(biaya_per_tugas(0.01, 0.3)["usd_per_berhasil"], 5))
    print("routing p=0,7 r=20:", hemat_routing(0.7, 20), "| router 90%:", {k: round(v, 4) for k, v in routing_tak_sempurna(0.7, 20, 0.9).items()})
    h = impas_host(4.29, 8, 0.2625, 22_282)
    print(f"impas 8×H100 vs $0,2625/1M: F ${h['biaya_tetap_bulan']:,.1f}/bulan, utilisasi impas {100 * h['utilisasi_impas']:.1f}%, mungkin={h['mungkin']}")


if __name__ == "__main__":
    _demo()
