r"""Uji project/llm_mini/agent.py (milik M32).  [dijalankan] — CPU, < 1 detik.

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe -m pytest -q code/test_agent.py
Yang diuji (R32 §11.2): empat kondisi berhenti (selesai, pengulangan, batas_putaran, anggaran_token), error tool
menjadi observasi tanpa menghentikan loop, konteks tumbuh tiap putaran, jejak JSON Lines, dan kerja sama dengan
ToolRegistry/ModelTiruan milik M31 (tools.py).
"""
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3] / "project"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from llm_mini.agent import HasilAgent, ModelTiruan, jalankan_agent, perkiraan_token, simpan_jejak  # noqa: E402
from llm_mini.tools import ToolRegistry, buat_registri, run_loop, pesan_user, skenario  # noqa: E402

KURS = {"USD": 16250, "EUR": 17600}


def kurs(mata_uang):
    return {"rupiah": KURS[mata_uang.upper()]}


def test_berhasil_tiga_langkah():
    m = ModelTiruan([
        {"pikiran": "USD", "tool": "kurs", "argumen": {"mata_uang": "USD"}},
        {"pikiran": "EUR", "tool": "kurs", "argumen": {"mata_uang": "EUR"}},
        {"pikiran": "jawab", "jawaban": "USD Rp16.250; EUR Rp17.600"}])
    h = jalankan_agent(m, {"kurs": kurs}, "Berapa kurs USD dan EUR?")
    assert isinstance(h, HasilAgent)
    assert (h.status, h.putaran, len(h.jejak)) == ("selesai", 3, 3)
    assert h.jawaban.startswith("USD")
    assert json.loads(h.jejak[0].hasil) == {"rupiah": 16250}
    assert m.panjang_riwayat == [1, 3, 5]            # tiap putaran menambah 2 pesan: tool call + hasil


def test_pengulangan_identik_berhenti_di_putaran_ketiga():
    m = ModelTiruan([{"pikiran": "lagi", "tool": "kurs", "argumen": {"mata_uang": "JPY"}}])
    h = jalankan_agent(m, {"kurs": kurs}, "kurs JPY?", batas_putaran=10, batas_ulang=3)
    assert (h.status, h.putaran) == ("pengulangan", 3)
    assert "dihentikan" in h.jejak[-1].hasil
    assert m.i == 3                                  # model dipanggil 3 kali; tool hanya dijalankan 2 kali


def test_argumen_berganti_berhenti_di_batas_putaran():
    # pola jejak G1 R32: kueri selalu berbeda, jadi detektor tool call identik tidak menyala
    kueri = ["versi terbaru kursus-x", "kursus-x versi terbaru", "kursus-x latest version", "kursus-x versi terbaru 2026",
             "versi kursus-x", "\"kursus-x\" versi", "kursus-x release", "kursus-x changelog terbaru"]
    m = ModelTiruan([{"pikiran": "cari", "tool": "cari_web", "argumen": {"kueri": q}} for q in kueri])
    hasil_g1 = iter(["3 hasil, tanpa angka versi"] + ["3 hasil yang sama"] * 7)     # hasil tool jejak G1
    h = jalankan_agent(m, {"cari_web": lambda kueri: next(hasil_g1)}, "versi kursus-x?", batas_putaran=8)
    assert (h.status, h.putaran, h.jawaban) == ("batas_putaran", 8, None)
    hasil = [lk.hasil for lk in h.jejak]
    assert hasil[0] == "3 hasil, tanpa angka versi" and hasil.count("3 hasil yang sama") == 7
    # detektor berbasis HASIL (latihan 32.1) akan menyala di putaran 4: hasil putaran 2, 3, 4 identik
    assert hasil[1] == hasil[2] == hasil[3] and hasil[0] != hasil[1]


def test_error_tool_menjadi_observasi():
    def rusak(x):
        raise RuntimeError("koneksi putus")
    m = ModelTiruan([
        {"pikiran": "coba", "tool": "rusak", "argumen": {"x": 1}},
        {"pikiran": "coba tool lain", "tool": "kurs", "argumen": {"mata_uang": "EUR"}},
        {"pikiran": "selesai", "jawaban": "EUR Rp17.600"}])
    h = jalankan_agent(m, {"rusak": rusak, "kurs": kurs}, "tugas")
    assert h.status == "selesai" and h.putaran == 3
    assert "Error" in h.jejak[0].hasil and "RuntimeError" in h.jejak[0].hasil
    assert "koneksi putus" not in h.jejak[0].hasil   # detail exception tidak bocor ke model (aturan M31)


def test_tool_tidak_dikenal_dan_argumen_tidak_sah():
    reg = buat_registri()                            # registri M31 dengan skema ketat
    m = ModelTiruan([
        {"pikiran": "", "tool": "hapus_semua", "argumen": {}},
        {"pikiran": "", "tool": "tambah", "argumen": {"a": 3, "b": "empat"}},
        {"pikiran": "", "tool": "tambah", "argumen": {"a": 3, "b": 4}},
        {"pikiran": "", "jawaban": "7"}])
    h = jalankan_agent(m, reg, "3 tambah 4?")
    assert [lk.hasil for lk in h.jejak[:3]] == ["Tool tidak dikenal: hapus_semua",
                                                "Argumen tidak sah: b: 'empat' bukan bertipe integer", "7"]
    assert h.status == "selesai"


def test_anggaran_token():
    m = ModelTiruan([{"pikiran": "cari", "tool": "cari_web", "argumen": {"kueri": f"q{i}"}} for i in range(50)])
    h = jalankan_agent(m, {"cari_web": lambda kueri: "x" * 400}, "tugas", batas_putaran=50, anggaran_token=300)
    assert h.status == "anggaran_token"
    assert h.jejak[-1].token_konteks <= 300 < h.jejak[-1].token_konteks + 120


def test_konteks_tumbuh_tiap_putaran():
    m = ModelTiruan([{"pikiran": "cari", "tool": "cari_web", "argumen": {"kueri": f"q{i}"}} for i in range(6)])
    h = jalankan_agent(m, {"cari_web": lambda kueri: "hasil"}, "tugas", batas_putaran=6)
    tok = [lk.token_konteks for lk in h.jejak]
    assert all(b > a for a, b in zip(tok, tok[1:]))
    assert perkiraan_token([pesan_user("abcd")]) == len(json.dumps([pesan_user("abcd")], ensure_ascii=False)) // 4


def test_simpan_jejak_jsonl(tmp_path):
    m = ModelTiruan([{"pikiran": "USD", "tool": "kurs", "argumen": {"mata_uang": "USD"}},
                     {"pikiran": "jawab", "jawaban": "Rp16.250"}])
    h = jalankan_agent(m, {"kurs": kurs}, "kurs USD?")
    p = tmp_path / "jejak.jsonl"
    simpan_jejak(h, str(p))
    baris = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert [b["jenis"] for b in baris] == ["putaran", "putaran", "ringkasan"]
    assert baris[0]["konteks_masuk"] == h.jejak[0].token_konteks and baris[0]["tool"] == "kurs"
    assert baris[-1] == {"jenis": "ringkasan", "status": "selesai", "jawaban": "Rp16.250", "putaran": 2}


def test_model_m31_lewat_loop_agent():
    # respons gaya M31 (blok tool_use + stop_reason) diterima; skenario A selesai seperti di run_loop
    teks, model = skenario("A")
    h = jalankan_agent(model, buat_registri(), teks)
    assert (h.status, h.jawaban) == ("selesai", "Hewan dewi adalah kucing.")
    # skenario D: run_loop M31 berhenti di batas putaran, loop agent berhenti lebih awal karena pengulangan
    teks, model = skenario("D")
    r = run_loop(model, buat_registri(), [pesan_user(teks)], max_turns=8)
    teks, model = skenario("D")
    h = jalankan_agent(model, buat_registri(), teks, batas_putaran=8)
    assert r["status"] == "batas putaran" and r["turns"] == 8
    assert (h.status, h.putaran) == ("pengulangan", 3)


def test_kamus_dibungkus_registri():
    assert isinstance(ToolRegistry(), ToolRegistry)
    m = ModelTiruan([{"pikiran": "", "tool": "kurs", "argumen": {"mata_uang": "eur"}}, {"pikiran": "", "jawaban": "ok"}])
    h = jalankan_agent(m, {"kurs": kurs}, "kurs eur")
    assert json.loads(h.jejak[0].hasil) == {"rupiah": 17600}
