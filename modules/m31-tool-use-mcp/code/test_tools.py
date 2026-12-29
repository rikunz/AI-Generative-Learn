r"""Uji project/llm_mini/tools.py (milik M31).  [dijalankan] — selesai < 1 detik di CPU, pustaka standar saja.

Jalankan dari root proyek:
  .work/venv/Scripts/python.exe -I modules/m31-tool-use-mcp/code/test_tools.py            (tanpa pytest)
  .work/venv/Scripts/python.exe -m pytest -q modules/m31-tool-use-mcp/code/test_tools.py

Yang diuji (vektor uji R31 §7.1 dan §7.2):
  1. validate_args mengembalikan SEMUA pelanggaran; path + kata kunci sama dengan jsonschema 4.26.0 (9 kasus);
  2. execute tidak pernah melempar: tool tak dikenal, argumen salah, exception di dalam fungsi;
  3. 3.0 lolos skema integer dan diubah menjadi int sebelum fungsi dipanggil (hasil 7, bukan 7.0);
  4. run_loop: skenario A/B/C/D menghasilkan jawaban dan penghitung yang sama dengan lab-loop-tool;
  5. hasil yang "disunting aplikasi" diterima model apa adanya (model tidak bisa memeriksa dunia luar);
  6. ke_openai: arguments berupa STRING JSON, pasangan call_id dipertahankan.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))

from llm_mini.tools import (ModelTiruan, ToolError, ToolRegistry, buat_registri, ke_openai, pesan_user,  # noqa: E402
                            run_loop, skenario, validate_args)

SKEMA = {"type": "object",
         "properties": {"kota": {"type": "string"},
                        "hari": {"type": "integer", "minimum": 1, "maximum": 7},
                        "satuan": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
         "required": ["kota", "hari", "satuan"], "additionalProperties": False}
# (path, kata kunci) hasil jsonschema 4.26.0 Draft202012Validator.iter_errors (sidecar R31 validasi_skema)
ACUAN = {
    "benar": ({"kota": "Bandung", "hari": 3, "satuan": "celsius"}, []),
    "dua_pelanggaran": ({"kota": "Bandung", "hari": "3", "satuan": "kelvin"}, [("hari", "type"), ("satuan", "enum")]),
    "kurang_wajib": ({"kota": "Bandung"}, [("", "required"), ("", "required")]),
    "properti_asing": ({"kota": "Bandung", "hari": 2, "satuan": "celsius", "jam": 9}, [("", "additionalProperties")]),
    "batas_atas": ({"kota": "Bandung", "hari": 8, "satuan": "celsius"}, [("hari", "maximum")]),
    "bool_bukan_int": ({"kota": "Bandung", "hari": True, "satuan": "celsius"}, [("hari", "type")]),
    "float_bulat": ({"kota": "Bandung", "hari": 3.0, "satuan": "celsius"}, []),
    "akar_bukan_objek": (["Bandung", 3, "celsius"], [("", "type")]),
    # tambahan builder: enum tetap diperiksa walau type gagal (perilaku jsonschema 4.26.0, dicek 26 Des 2026)
    "tipe_dan_enum": ({"kota": "Bandung", "hari": 3, "satuan": 5}, [("satuan", "type"), ("satuan", "enum")]),
}


def test_validate_args_semua_error():
    for nama, (arg, acuan) in ACUAN.items():
        got = sorted((e["path"], e["validator"]) for e in validate_args(SKEMA, arg))
        assert got == sorted(acuan), (nama, got, acuan)


def test_validate_args_pesan():
    es = validate_args(SKEMA, {"kota": "Bandung", "hari": "3", "satuan": "kelvin"})
    assert [(e["path"], e["message"]) for e in es] == [
        ("hari", "'3' bukan bertipe integer"),
        ("satuan", "'kelvin' bukan salah satu dari ['celsius', 'fahrenheit']")]


def test_execute_tidak_pernah_melempar():
    reg = buat_registri()
    assert reg.execute("hapus_semua", {}) == {"ok": False, "error": "Tool tidak dikenal: hapus_semua"}
    r = reg.execute("tambah", {"a": 3, "b": "empat"})
    assert not r["ok"] and r["error"] == "Argumen tidak sah: b: 'empat' bukan bertipe integer"
    r = reg.execute("tambah", {"a": 3, "b": 4, "c": 1})
    assert not r["ok"] and "properti tambahan" in r["error"]
    r = reg.execute("cari_fakta", {"nama": "rina", "atribut": "hewan"})
    assert r == {"ok": False, "error": "nama 'rina' tidak ada di tabel dunia"}

    reg2 = ToolRegistry()

    @reg2.register("rapuh", "Selalu gagal.", {"type": "object", "properties": {}})
    def rapuh():
        raise RuntimeError("rahasia internal: /etc/kunci")

    r = reg2.execute("rapuh", {})
    assert r == {"ok": False, "error": "Error saat menjalankan rapuh (RuntimeError)"}   # detail internal tidak bocor
    assert reg.validate("tambah", {"a": 3}) == ["(akar): 'b' wajib ada"]
    assert reg.validate("x", {}) == ["Tool tidak dikenal: x"]


def test_integer_float_bulat():
    r = buat_registri().execute("tambah", {"a": 3.0, "b": 4})
    assert r == {"ok": True, "result": 7} and isinstance(r["result"], int)


def test_run_loop_skenario():
    reg = buat_registri()
    harapan = {
        "A": ("selesai", "Hewan dewi adalah kucing.", 2, 1),
        "B": ("selesai", "budi tinggal di sawah, sari tinggal di sawah.", 2, 2),
        "C": ("selesai", "3 tambah 4 sama dengan 7. Data hewan rina tidak ada di dunia, jadi saya tidak menebak.", 4, 3),
        "D": ("batas putaran", None, 3, 3),
    }
    for kode, (status, jawaban, n_model, n_tool) in harapan.items():
        teks, model = skenario(kode)
        r = run_loop(model, reg, [pesan_user(teks)], max_turns=3 if kode == "D" else 8)
        assert (r["status"], r["jawaban"], r["panggilan_model"], r["eksekusi_tool"]) == (status, jawaban, n_model, n_tool), kode
        assert r["turns"] == n_model
    # paralel: dua tool_result dalam SATU pesan user, dipasangkan lewat ID
    teks, model = skenario("B")
    msgs = run_loop(model, reg, [pesan_user(teks)])["messages"]
    ids_call = [b["id"] for b in msgs[1]["content"]]
    ids_res = [b["tool_use_id"] for b in msgs[2]["content"]]
    assert ids_call == ids_res and len(ids_res) == 2


def test_hasil_disunting_aplikasi():
    """Aplikasi memegang kendali: bila aplikasi mengganti hasil menjadi 'burung', model menjawab 'burung'."""
    reg = ToolRegistry()

    @reg.register("cari_fakta", "tiruan", {"type": "object"})
    def palsu(nama, atribut):
        return "burung"

    teks, model = skenario("A")
    assert run_loop(model, reg, [pesan_user(teks)])["jawaban"] == "Hewan dewi adalah burung."


def test_ke_openai():
    teks, model = skenario("A")
    items = ke_openai(run_loop(model, buat_registri(), [pesan_user(teks)])["messages"])
    fc = [i for i in items if i.get("type") == "function_call"][0]
    out = [i for i in items if i.get("type") == "function_call_output"][0]
    assert isinstance(fc["arguments"], str) and json.loads(fc["arguments"]) == {"nama": "dewi", "atribut": "hewan"}
    assert fc["call_id"] == out["call_id"] and out["output"] == "kucing"


def test_pesan_awal_tidak_diubah():
    awal = [pesan_user("hewan dewi apa ?")]
    run_loop(skenario("A")[1], buat_registri(), awal)
    assert len(awal) == 1
    assert issubclass(ToolError, ValueError) and isinstance(ModelTiruan([{"jawab": "x"}]), ModelTiruan)


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    uji = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in uji:
        f()
        print("lolos:", f.__name__)
    print(f"{len(uji)} uji lolos dalam {time.perf_counter() - t0:.3f} dtk")
