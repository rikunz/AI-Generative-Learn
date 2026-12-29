"""Gerbang evaluasi tiga hasil (LOLOS / RAGU / GAGAL) dengan interval kepercayaan berpasangan, sebagai uji pytest.

Pemilik: M46 LLMOps & capstone (modules/m46-llmops-capstone, bagian s-evaluasi-di-ci).
Tingkat verifikasi: [dijalankan] — non-neural, ±1–3 detik di CPU (batas CURRICULUM §5: ≤ 60 detik).

Model yang diuji adalah n-gram Bahasa Mini (add-k, k = 0,01), BUKAN GPT mini berbobot acak: model acak tidak
punya mutu yang bisa "turun", jadi gerbang tidak bisa diuji padanya. Soal = 78 pilihan ganda Bahasa Mini v1 yang
sama dengan M40 (``llm_mini.eval.soal_bahasa_mini``). Statistik berpasangan dari ``llm_mini.eval.paired_diff`` (M40);
fungsi keputusan ``gate3`` didefinisikan di berkas ini karena M46 tidak memiliki modul ``llm_mini``.

Aturan gerbang (research/R46-llmops-capstone.md §2.3):
    selisih = akurasi kandidat − akurasi dasar, SE berpasangan (pembagi n − 1), CI = selisih ± z·SE
    GAGAL  bila batas atas CI < 0         (ada bukti kandidat lebih buruk)
    LOLOS  bila batas bawah CI > −margin  (cukup bukti kandidat tidak lebih buruk dari toleransi)
    RAGU   selain itu                     (data belum cukup: tambah soal atau tinjauan manusia)

Jalankan dari folder project/:  python -m pytest -q tests/test_eval_gate.py
"""
import math

import pytest

from llm_mini import bahasa_mini as bm
from llm_mini.eval import NGram, paired_diff, soal_bahasa_mini
from llm_mini.rng import Rng

MARGIN = 0.03          # toleransi penurunan yang masih boleh (3 poin persentase)
Z95 = 1.959964         # z dua sisi 95%, sama dengan lab-gerbang-regresi


def gate3_counts(n, b, c, margin=MARGIN, z=Z95):
    """Keputusan dari hitungan saja. b = soal yang HANYA benar di dasar, c = HANYA benar di kandidat."""
    if n < 2:
        raise ValueError("butuh n >= 2 soal (varians tak terdefinisi untuk n = 1)")
    diff = (c - b) / n
    var = ((b + c) - n * diff * diff) / (n - 1)
    se = math.sqrt(max(var, 0.0) / n)
    lo, hi = diff - z * se, diff + z * se
    return "GAGAL" if hi < 0 else "LOLOS" if lo > -margin else "RAGU"


def gate3(cand, base, margin=MARGIN, z=Z95):
    """Keputusan dari skor per soal (0/1) dua versi pada soal yang SAMA dan urutan yang sama.

    Arah selisih: paired_diff(a, b) menghitung mean(a − b), jadi kandidat dipanggil PERTAMA agar selisih
    positif = kandidat lebih baik. Di keluaran paired_diff, kunci "b" = soal a-saja (di sini: kandidat-saja)
    dan "c" = soal b-saja (di sini: dasar-saja) — kebalikan penamaan b/c di gerbang ini.
    """
    pd = paired_diff(cand, base)
    lo, hi = pd["diff"] - z * pd["se"], pd["diff"] + z * pd["se"]
    keputusan = "GAGAL" if hi < 0 else "LOLOS" if lo > -margin else "RAGU"
    return {"keputusan": keputusan, "n": pd["n"], "b": pd["c"], "c": pd["b"], "selisih": pd["diff"],
            "se": pd["se"], "ci": (lo, hi), "aturan": "tiga_hasil", "margin": margin, "z": z}


def skor_per_soal(logprob_fn, items):
    """1 bila opsi benar SENDIRIAN punya log-peluang tertinggi; seri dihitung SALAH.

    Target selalu di indeks 0 pada soal Bahasa Mini. Aturan "indeks pertama menang" (argmax biasa) akan
    diam-diam memberi poin pada setiap seri, sehingga model rusak yang memberi skor sama ke semua opsi
    tampak pintar (lihat test_seri_harus_dihitung_salah).
    """
    out = []
    for it in items:
        s = [logprob_fn(list(it.get("konteks", [bm.EOS])), list(o)) for o in it["opsi"]]
        best = max(s)
        menang = [i for i, x in enumerate(s) if x == best]
        out.append(int(menang == [it["target"]]))
    return out


def skor_indeks_pertama(logprob_fn, items):
    """Argmax biasa: seri dimenangkan indeks terkecil. Hanya untuk menunjukkan bias, jangan dipakai di gerbang."""
    out = []
    for it in items:
        s = [logprob_fn(list(it.get("konteks", [bm.EOS])), list(o)) for o in it["opsi"]]
        out.append(int(max(range(len(s)), key=lambda i: s[i]) == it["target"]))
    return out


@pytest.fixture(scope="module")
def setup():
    items = soal_bahasa_mini()                               # 78 soal: 18 fakta dunia, 30 salin, 30 aturan
    train = bm.stream(bm.corpus(20000, 1))                   # aliran training: … </s> … </s>
    base = NGram(3).fit(train).logprob_fn                    # versi dasar: 3-gram
    return items, train, skor_per_soal(base, items)


def test_arah_selisih_paired_diff():
    """Kandidat dipanggil pertama: selisih positif berarti kandidat lebih baik."""
    pd = paired_diff([1, 1, 0, 1], [1, 0, 0, 1])            # kandidat benar 3, dasar benar 2
    assert pd["diff"] == pytest.approx(0.25)
    assert (pd["b"], pd["c"]) == (1, 0)                      # "b" = kandidat-saja di konvensi paired_diff


def test_identik_lolos(setup):
    items, train, pb = setup
    same = skor_per_soal(NGram(3).fit(train).logprob_fn, items)
    g = gate3(same, pb)
    assert sum(pb) == 31                                     # 31/78, sama dengan M40 dan R46
    assert (g["b"], g["c"], g["keputusan"]) == (0, 0, "LOLOS")


def test_bug_pemotongan_gagal(setup):
    """Bug pra-pemrosesan: 3 token terakhir tiap kalimat training dibuang."""
    items, _, pb = setup
    rusak = NGram(3).fit(bm.stream([s[:-3] if len(s) > 4 else s for s in bm.corpus(20000, 1)])).logprob_fn
    g = gate3(skor_per_soal(rusak, items), pb)
    assert g["keputusan"] == "GAGAL" and g["ci"][1] < 0


def test_unigram_ragu_bukan_setara(setup):
    """Akurasi sama persis (31/78) tetapi 42 soal berganti benar/salah: belum tahu, bukan setara."""
    items, train, pb = setup
    uni = skor_per_soal(NGram(1).fit(train).logprob_fn, items)
    g = gate3(uni, pb)
    assert sum(uni) == sum(pb)
    assert g["b"] + g["c"] >= 30                             # banyak soal diskordan (R46: 21 + 21)
    assert g["ci"][0] < -MARGIN < 0 < g["ci"][1]             # CI memuat −m dan 0 sekaligus
    assert g["keputusan"] == "RAGU"


def test_bigram_gagal(setup):
    items, train, pb = setup
    g = gate3(skor_per_soal(NGram(2).fit(train).logprob_fn, items), pb)
    assert g["keputusan"] == "GAGAL"


def test_seri_harus_dihitung_salah(setup):
    """Model rusak memberi skor sama ke banyak opsi. Bila seri dimenangkan indeks 0 (= jawaban benar), ia lolos."""
    items, _, pb = setup
    rusak = NGram(3).fit(bm.stream([s[:-3] if len(s) > 4 else s for s in bm.corpus(20000, 1)])).logprob_fn
    jujur = skor_per_soal(rusak, items)
    bias = skor_indeks_pertama(rusak, items)
    assert sum(bias) - sum(jujur) >= 30                      # puluhan seri berubah menjadi "benar"
    assert gate3(jujur, pb)["keputusan"] == "GAGAL"
    assert gate3(bias, pb)["keputusan"] == "LOLOS"           # bias harness menyembunyikan regresi


def test_gate3_sama_dengan_hitungan(setup):
    """Keputusan dari skor per soal = keputusan dari hitungan (n, b, c)."""
    items, train, pb = setup
    for n_ in (1, 2, 3):
        cand = skor_per_soal(NGram(n_).fit(train).logprob_fn, items)
        g = gate3(cand, pb)
        assert g["keputusan"] == gate3_counts(g["n"], g["b"], g["c"])


@pytest.mark.parametrize("n,b,c,expected", [
    (200, 0, 0, "LOLOS"), (200, 12, 8, "RAGU"), (200, 15, 6, "GAGAL"), (1000, 52, 42, "LOLOS"),
    (1000, 60, 30, "GAGAL"), (78, 21, 21, "RAGU"), (1000, 40, 58, "LOLOS"), (78, 7, 0, "GAGAL"),
    (78, 0, 2, "LOLOS"), (500, 44, 52, "LOLOS"), (2000, 110, 90, "LOLOS")])
def test_vektor_keputusan(n, b, c, expected):
    """Vektor uji dari research §7.2 (dihitung kode, bukan tebakan)."""
    assert gate3_counts(n, b, c) == expected


def test_n_kurang_dari_dua_ditolak():
    with pytest.raises(ValueError):
        gate3_counts(1, 0, 0)


def test_gagal_palsu_terkendali():
    """Mutu sama (δ = 0), n 200, akurasi dasar 0,80, laju diskordan 0,10, 1.000 run, Rng(46):
    gerbang naif ("skor turun = gagal") gagal 443 kali; gerbang tiga hasil hanya 18 kali GAGAL."""
    n, pB, d, R = 200, 0.80, 0.10, 1000
    p10 = p01 = d / 2
    p11 = pB - p10
    t1, t2 = p11, p11 + p10
    t3 = t2 + p01
    rng = Rng(46)
    gagal_naif = gagal_tiga = ragu = 0
    for _ in range(R):
        b = c = 0
        for _ in range(n):
            u = rng.uniform()
            if t1 <= u < t2:
                b += 1
            elif t2 <= u < t3:
                c += 1
        gagal_naif += c < b
        k = gate3_counts(n, b, c)
        gagal_tiga += k == "GAGAL"
        ragu += k == "RAGU"
    assert (gagal_tiga, gagal_naif, ragu) == (18, 443, 697)  # sama dengan vektor uji lab (seed 46)
    assert gagal_tiga / R <= 0.05 and gagal_naif / R > 0.30
