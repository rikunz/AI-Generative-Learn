"""Uji rag.py (M29): rumus chunk, chunking korpus Arunika, prompt bersumber, pemeriksa dukungan, generator tiruan.

Pemilik: M29 RAG (modules/m29-rag/) · rancangan: research/R29-rag.md §7.4 dan §11. Tanpa model dan tanpa jaringan
(< 5 detik). Uji IndeksRAG memakai retrieval.py milik M28 dan dilewati selama berkas itu masih stub.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from llm_mini import rag

ROOT = Path(__file__).resolve().parents[2]
S = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))
DOCS = S["korpus_arunika"]["dokumen"]
QS = {q["id"]: q for q in S["pertanyaan_uji"]["pertanyaan"]}


def simulasi(D, c, o):
    """Jendela geser token demi token: (jumlah chunk, total token)."""
    s = tot = n = 0
    while True:
        n += 1
        tot += min(c, D - s)
        if s + c >= D:
            return n, tot
        s += c - o


def test_rumus_chunk_cocok_simulasi():
    assert rag.jumlah_chunk(1_000_000, 800, 400) == 2499 and rag.token_indeks(1_000_000, 800, 400) == 1_999_200
    assert (rag.jumlah_chunk(2988, 200, 50), rag.token_indeks(2988, 200, 50)) == (20, 3938)
    assert (rag.jumlah_chunk(10_000, 256, 64), rag.token_indeks(10_000, 256, 64)) == (52, 13_264)
    assert (rag.jumlah_chunk(100, 128, 32), rag.token_indeks(100, 128, 32)) == (1, 100)
    for D, c, o in [(1_000_000, 512, 128), (1_000_000, 512, 0), (777, 64, 16), (65, 64, 63), (64, 64, 0)]:
        assert (rag.jumlah_chunk(D, c, o), rag.token_indeks(D, c, o)) == simulasi(D, c, o)
    with pytest.raises(ValueError):
        rag.jumlah_chunk(100, 32, 32)


def test_chunk_struktur_46_chunk_acuan():
    ch = rag.chunks_korpus(DOCS, c=64, judul=True)
    ref = S["chunks_acuan"]["chunks"]
    assert len(ch) == 46 and [c["id"] for c in ch] == [c["id"] for c in ref]
    assert all(a["text"] == b["text"] for a, b in zip(ch, ref))
    assert [t for d in DOCS for t in rag.chunk_struktur(d["teks"], 64, judul=True)] == [c["text"] for c in ref]
    d9 = next(c for c in ch if c["id"] == "D09-00")
    assert ch.index(d9) == 37 and d9["tanggal"] == "2026-11-15" and d9["bagian"] == "Denda keterlambatan yang baru"


def test_chunk_tetap_dan_tumpang_tindih():
    assert sum(len(rag.doc_plain(d["teks"]).split()) for d in DOCS) == 1701
    for c, o, n, kata in [(16, 0, 111, 1701), (32, 16, 101, 3157), (64, 16, 37, 2133), (256, 0, 10, 1701)]:
        ch = [t for d in DOCS for t in rag.chunk_tetap(d["teks"], c, o)]
        assert (len(ch), sum(len(t.split()) for t in ch)) == (n, kata)
    a, b = rag.chunk_tetap(DOCS[2]["teks"], 32, 8)[:2]
    assert a.split()[-8:] == b.split()[:8]        # 8 kata dipakai bersama oleh dua chunk berurutan


def test_susun_prompt_template_r29():
    ch = {c["id"]: c for c in rag.chunks_korpus(DOCS)}
    p = rag.susun_prompt(QS["Q17"]["q"], [ch["D09-00"], ch["D03-02"]])
    baris = p.split("\n")
    assert baris[0].startswith("[instruksi] Jawab hanya berdasarkan sumber.") and baris[3] == "[sumber]"
    assert baris[4].startswith("[D09-00] (2026-11-15) Pengumuman Perubahan Layanan")
    assert baris[5].startswith("[D03-02] (2024-07-01) Peraturan Peminjaman")
    assert baris[-1] == "[pertanyaan] Berapa denda keterlambatan per buku per hari saat ini?"
    assert "(2026-11-15)" not in rag.susun_prompt("x", [ch["D09-00"]], tanggal=False)


def test_cek_dukungan_vektor_uji_r29():
    CH = {c["id"]: c["text"] for c in S["chunks_acuan"]["chunks"]}
    kasus = [  # (kalimat, konteks, label, recall)  — R29 §7.4, theta = 0,6
        ("Ya, perpustakaan menyediakan parkir sepeda motor gratis di halaman depan [D05-05].", ["D05-05", "D04-03", "D08-03"], "didukung", 0.7778),
        ("Mahasiswa membayar Rp20.000 per tahun [D02-02].", ["D02-02", "D06-04", "D02-01"], "didukung", 0.6667),
        ("Pada 13 Januari 2027 sesi Dongeng Anak diadakan di aula karena ruang anak sedang direnovasi [D09-02].",
         ["D06-01", "D09-02", "D06-00"], "angka tidak cocok", 0.6923),
        ("Denda dapat dihapus bila anggota menyumbangkan satu buku baru [D07-01].", ["D03-02", "D09-00", "D03-01"], "tidak didukung", 0.25),
        ("Jam perpustakaan buka pada hari Sabtu adalah 09.00 sampai 16.00 [D01-02].", ["D01-02", "D01-03", "D09-03"], "didukung", 1.0),
        ("Perpustakaan tidak meminjamkan laptop kepada pengunjung.", ["D04-01", "D10-00", "D08-02"], "tidak didukung", 0.3333),
    ]
    for kal, kon, lab, rec in kasus:
        r = rag.cek_dukungan(kal, CH, konteks=kon)[0]
        assert (r["label"], r["recall_konten"]) == (lab, rec), kal
    r = rag.cek_dukungan("Denda dapat dihapus bila anggota menyumbangkan satu buku baru [D07-01].", CH, konteks=["D03-02", "D09-00"])[0]
    assert r["di_konteks"] is False                                    # sitasi valid, tetapi di luar prompt
    assert rag.cek_dukungan("Tidak ada di dokumen.", CH)[0]["label"] == "abstain"
    assert rag.cek_dukungan("Buka pukul 08.00 [D99-01].", CH)[0]["label"] == "sitasi tidak valid"
    assert len(rag.cek_dukungan("Kalimat satu [D01-00]. Kalimat dua [D01-01].", CH)) == 2


def test_generator_tiruan_deterministik():
    ch = {c["id"]: c for c in rag.chunks_korpus(DOCS)}
    kon = [ch["D04-03"], ch["D10-00"], ch["D01-00"]]
    j1 = rag.generator_tiruan(QS["Q25"]["q"], kon)
    assert j1 == rag.generator_tiruan(QS["Q25"]["q"], kon) and j1.endswith("[D04-03].") and "Arunika-Publik" in j1
    assert rag.generator_tiruan(QS["Q49"]["q"], [ch["D08-00"], ch["D05-04"], ch["D01-00"]]) == "Tidak ada di dokumen."
    # Keterbatasan yang disengaja: tumpang-tindih leksikal 3/6 (perpustakaan, kota, arunika) sudah melewati ambang 0,5,
    # jadi pertanyaan tak terjawab Q46 ("Siapa nama kepala ...?") tetap "dijawab" dengan kalimat yang tidak menjawab.
    q46 = rag.generator_tiruan(QS["Q46"]["q"], [ch["D01-00"], ch["D01-01"], ch["D10-02"]])
    assert q46.startswith("Perpustakaan Kota Arunika adalah perpustakaan umum") and q46.endswith("[D01-00].")
    r = rag.cek_dukungan(j1, {c["id"]: c["text"] for c in kon})
    assert r[0]["label"] == "didukung"


def _embed_mainan(texts):
    """Embedding mainan deterministik: hash token ke 64 dimensi, lalu normalisasi L2 (bukan model)."""
    X = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in rag._tok(t):
            X[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def _indeks_atau_lewati(embed=None):
    try:
        return rag.IndeksRAG(rag.chunks_korpus(DOCS), embed=embed)
    except NotImplementedError:
        pytest.skip("retrieval.py (M28) masih stub: uji IndeksRAG menunggu builder M28")


def test_indeks_rag_bm25_dense_hybrid():
    ix = _indeks_atau_lewati(_embed_mainan)
    top = ix.cari(QS["Q25"]["q"], k=3, mode="bm25")
    assert top[0]["id"] == "D04-03" and top[0]["peringkat"] == 1 and len(top) == 3
    assert ix.cari("parkir motor", k=1)[0]["id"] == "D05-05"
    for mode in ("dense", "hybrid"):
        hasil = ix.cari(QS["Q25"]["q"], k=5, mode=mode)
        assert len(hasil) == 5 and len({h["id"] for h in hasil}) == 5
    out = rag.jalankan(QS["Q25"]["q"], ix, k=3)
    assert out["konteks"][0] == "D04-03" and out["jawaban"].endswith("[D04-03].") and out["cek"][0]["label"] == "didukung"
    assert math.isfinite(top[0]["skor"])
