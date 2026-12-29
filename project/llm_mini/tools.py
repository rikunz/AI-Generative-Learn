r"""Registri tool, validasi skema, dan loop pemanggilan dengan model tiruan.

Pemilik: M31 Tool use & MCP · rancangan: research/R31-tool-use-mcp.md §11.
Antarmuka publik dari stub orchestrator (Fase 0B, 24 Des 2026) dipertahankan persis:
    Tool(name, description, parameters, fn)
    ToolRegistry.register(name, description, parameters) -> dekorator
    ToolRegistry.schemas() -> list[dict]
    ToolRegistry.validate(name, args) -> list[str]
    ToolRegistry.execute(name, args) -> {"ok": bool, "result" | "error": ...}   (tidak pernah melempar)
    run_loop(model, registry, messages, max_turns=8) -> {"messages", "turns", "status", ...}
Dipakai M32 (agent memakai ToolRegistry dan run_loop) dan M43 (guardrail membungkus execute).
Tambahan publik (tidak mengubah antarmuka stub): validate_args, ToolError, ToolRegistry.run_call,
DUNIA, buat_registri, ModelTiruan, pesan_user, skenario, ke_openai; parameter keyword-only `log` di run_loop.

Tingkat verifikasi: [dijalankan]. Dari folder project/:  python -m llm_mini.tools   (< 1 detik)
Uji: modules/m31-tool-use-mcp/code/test_tools.py (pytest, < 1 detik).
Inti hanya pustaka standar; jsonschema hanya dipakai di blok uji paritas bila terpasang.

Gagasan utama modul M31: model tidak menjalankan apa pun. Model hanya MENULIS tool call (nama + argumen).
Kode di berkas inilah, yaitu aplikasi, yang memvalidasi, menjalankan atau menolak, lalu mengirim hasilnya
kembali ke model sebagai data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

# ---------------------------------------------------------------------------------------------------------------
# 1. Validator mini: subset JSON Schema 2020-12
# ---------------------------------------------------------------------------------------------------------------
# JSON Schema: "integer" = angka tanpa bagian pecahan (3.0 sah), dan boolean BUKAN angka (True tidak sah).
_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def _angka(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _sama(a: Any, b: Any) -> bool:
    """Kesamaan gaya JSON Schema untuk enum: 1 == 1.0, tetapi True ≠ 1 (boolean bukan angka)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def validate_args(schema: dict, value: Any, path: str = "") -> list[dict]:
    """Periksa `value` terhadap subset JSON Schema 2020-12 dan kembalikan SEMUA pelanggaran.

    Kata kunci yang didukung: type (termasuk larik tipe), properties, required, additionalProperties (false),
    enum, minimum, maximum, items. Tiap pelanggaran berupa {"path", "validator", "message"}; path memakai "/"
    (mis. "hari", "b/0") dan "" untuk akar. Semantiknya mengikuti jsonschema: tiap kata kunci diperiksa sendiri,
    dalam urutan kemunculannya di skema. minimum/maximum hanya berlaku untuk angka, kata kunci objek hanya untuk
    dict, items hanya untuk list; enum tetap diperiksa walau type gagal (satuan=5 → dua error: type dan enum).
    """
    errs: list[dict] = []
    for kw, arg in schema.items():
        if kw == "type":
            types = arg if isinstance(arg, list) else [arg]
            if not any(_TYPES[x](value) for x in types if x in _TYPES):
                errs.append({"path": path, "validator": "type", "message": f"{value!r} bukan bertipe {arg}"})
        elif kw == "enum":
            if not any(_sama(value, e) for e in arg):
                errs.append({"path": path, "validator": "enum", "message": f"{value!r} bukan salah satu dari {arg!r}"})
        elif kw == "minimum":
            if _angka(value) and value < arg:
                errs.append({"path": path, "validator": "minimum", "message": f"{value} kurang dari minimum {arg}"})
        elif kw == "maximum":
            if _angka(value) and value > arg:
                errs.append({"path": path, "validator": "maximum", "message": f"{value} lebih dari maksimum {arg}"})
        elif kw == "properties":
            if isinstance(value, dict):
                for k, sub in arg.items():
                    if k in value:
                        errs += validate_args(sub, value[k], f"{path}/{k}" if path else k)
        elif kw == "required":
            if isinstance(value, dict):
                for req in arg:
                    if req not in value:
                        errs.append({"path": path, "validator": "required", "message": f"'{req}' wajib ada"})
        elif kw == "additionalProperties":
            if arg is False and isinstance(value, dict):
                extra = [k for k in value if k not in schema.get("properties", {})]
                if extra:
                    errs.append({"path": path, "validator": "additionalProperties",
                                 "message": f"properti tambahan tidak diizinkan: {extra!r}"})
        elif kw == "items":
            if isinstance(value, list):
                for i, item in enumerate(value):
                    errs += validate_args(arg, item, f"{path}/{i}" if path else str(i))
    return errs


def _fmt(e: dict) -> str:
    return f"{e['path'] or '(akar)'}: {e['message']}"


def _rapikan_integer(schema: dict, args: dict) -> dict:
    """Sesudah validasi: 3.0 sah sebagai integer menurut JSON Schema, tetapi fungsi Python lalu menghasilkan
    float (3.0 + 4 = 7.0). Ubah nilai seperti itu menjadi int sebelum fungsi dipanggil."""
    props = schema.get("properties", {})
    out = dict(args)
    for k, v in args.items():
        if props.get(k, {}).get("type") == "integer" and isinstance(v, float) and v.is_integer():
            out[k] = int(v)
    return out


def _teks(x: Any) -> str:
    """Isi tool_result selalu teks: string apa adanya, nilai lain sebagai JSON."""
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------------------------
# 2. Registri tool
# ---------------------------------------------------------------------------------------------------------------
class ToolError(ValueError):
    """Error eksekusi yang pesannya sengaja diteruskan ke model (mis. "nama 'rina' tidak ada di tabel dunia").

    Exception lain disamarkan menjadi pesan umum, supaya detail internal (path berkas, kueri SQL, kunci API)
    tidak bocor ke konteks model. Pola yang sama dipakai SDK MCP Python (ToolError vs exception biasa).
    """


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                  # JSON Schema subset (lihat validate_args)
    fn: Callable[..., Any]

    def definition(self) -> dict:
        """Bentuk netral gaya Anthropic: {"name", "description", "input_schema"}."""
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, name: str, description: str, parameters: dict) -> Callable:
        """Dekorator: @reg.register("cari_fakta", "…", {…skema…})."""
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.tools[name] = Tool(name, description, parameters, fn)
            return fn
        return deco

    def schemas(self) -> list[dict]:
        """Definisi semua tool dalam urutan pendaftaran. Urutan yang tetap (deterministik) penting: definisi tool
        ada di awal prompt, jadi mengubah urutan membatalkan prompt cache seluruh awalan (M27)."""
        return [t.definition() for t in self.tools.values()]

    def validate(self, name: str, args: dict) -> list[str]:
        """Daftar pesan kesalahan (kosong = valid)."""
        tool = self.tools.get(name)
        if tool is None:
            return [f"Tool tidak dikenal: {name}"]
        return [_fmt(e) for e in validate_args(tool.parameters, args)]

    def execute(self, name: str, args: dict) -> dict:
        """{"ok": bool, "result" | "error": …}; tidak pernah melempar ke pemanggil.

        Urutan: tool dikenal? → argumen sah menurut skema? → panggil fungsi. Kegagalan di langkah mana pun
        menjadi DATA untuk model (error eksekusi), bukan crash aplikasi, supaya model bisa memperbaiki diri.
        """
        tool = self.tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"Tool tidak dikenal: {name}"}
        errs = validate_args(tool.parameters, args)
        if errs:
            return {"ok": False, "error": "Argumen tidak sah: " + "; ".join(_fmt(e) for e in errs)}
        try:
            out = tool.fn(**_rapikan_integer(tool.parameters, args))
        except ToolError as ex:
            return {"ok": False, "error": str(ex)}
        except Exception as ex:  # noqa: BLE001 — sengaja menangkap semua: aplikasi tidak boleh crash
            return {"ok": False, "error": f"Error saat menjalankan {name} ({type(ex).__name__})"}
        return {"ok": True, "result": out}

    def run_call(self, call: dict) -> dict:
        """Jalankan SATU blok tool_use {"id", "name", "input"} → blok tool_result yang dipasangkan lewat ID."""
        r = self.execute(call["name"], call.get("input", {}))
        return {"type": "tool_result", "tool_use_id": call["id"], "is_error": not r["ok"],
                "content": _teks(r["result"] if r["ok"] else r["error"])}


# ---------------------------------------------------------------------------------------------------------------
# 3. Dunia Bahasa Mini sebagai tool (FOUNDATION-SPEC §4, WORLD_SEED = 1948)
# ---------------------------------------------------------------------------------------------------------------
DUNIA: dict[str, dict[str, str]] = {
    "budi": {"hewan": "anjing", "warna": "putih", "tempat": "sawah"},
    "sari": {"hewan": "kambing", "warna": "merah", "tempat": "sawah"},
    "made": {"hewan": "anjing", "warna": "merah", "tempat": "sekolah"},
    "ucok": {"hewan": "ayam", "warna": "hitam", "tempat": "dapur"},
    "dewi": {"hewan": "kucing", "warna": "merah", "tempat": "dapur"},
    "agus": {"hewan": "ayam", "warna": "hitam", "tempat": "sawah"},
}
# rina dan joko muncul di korpus Bahasa Mini tetapi sengaja TIDAK punya baris: jawaban tentang mereka tidak ada.

DESKRIPSI_CARI_FAKTA = (
    "Cari satu fakta dunia Bahasa Mini untuk satu nama: hewan peliharaannya, warna hewan itu, atau tempat "
    "tinggalnya. Hanya enam nama yang punya data: budi, sari, made, ucok, dewi, agus. Pakai tool ini setiap kali "
    "pengguna bertanya tentang fakta dunia; jangan menjawab dari ingatan. Bila nama tidak ada di tabel, tool "
    "mengembalikan error dan jawabannya tidak boleh ditebak."
)
SKEMA_CARI_FAKTA = {
    "type": "object",
    "properties": {
        "nama": {"type": "string", "description": "nama orang dalam huruf kecil, mis. budi"},
        "atribut": {"type": "string", "enum": ["hewan", "warna", "tempat"]},
    },
    "required": ["nama", "atribut"],
    "additionalProperties": False,
}
DESKRIPSI_TAMBAH = (
    "Jumlahkan dua bilangan bulat 0 sampai 9 (aturan hitungan T6 Bahasa Mini) dan kembalikan hasilnya sebagai "
    "bilangan bulat. Pakai untuk pertanyaan seperti '3 tambah 4 berapa'. Argumen harus angka, bukan kata."
)
SKEMA_TAMBAH = {
    "type": "object",
    "properties": {
        "a": {"type": "integer", "minimum": 0, "maximum": 9},
        "b": {"type": "integer", "minimum": 0, "maximum": 9},
    },
    "required": ["a", "b"],
    "additionalProperties": False,
}


def buat_registri() -> ToolRegistry:
    """Registri baru berisi dua tool dunia Bahasa Mini. Selalu objek baru (tidak ada state global bersama)."""
    reg = ToolRegistry()

    @reg.register("cari_fakta", DESKRIPSI_CARI_FAKTA, SKEMA_CARI_FAKTA)
    def cari_fakta(nama: str, atribut: str) -> str:
        if nama not in DUNIA:
            raise ToolError(f"nama '{nama}' tidak ada di tabel dunia")
        return DUNIA[nama][atribut]

    @reg.register("tambah", DESKRIPSI_TAMBAH, SKEMA_TAMBAH)
    def tambah(a: int, b: int) -> int:
        return a + b

    return reg


# ---------------------------------------------------------------------------------------------------------------
# 4. Model tiruan berskenario dan loop pemanggilan
# ---------------------------------------------------------------------------------------------------------------
class ModelTiruan:
    """Model tiruan bernaskah. BUKAN neural network: ia membaca riwayat dan mengikuti naskah.

    Naskah = daftar langkah. Tiap langkah {"panggil": [(nama, argumen), ...]} (minta satu atau beberapa tool
    sekaligus) atau {"jawab": teks | fungsi(messages) -> teks}. Bila naskah habis, langkah terakhir diulang
    (berguna untuk mensimulasikan model yang terus meminta tool sampai batas putaran).
    """

    def __init__(self, skenario: list[dict]):
        self.skenario = list(skenario)
        self.langkah = 0

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        s = self.skenario[min(self.langkah, len(self.skenario) - 1)]
        self.langkah += 1
        if "jawab" in s:
            teks = s["jawab"](messages) if callable(s["jawab"]) else s["jawab"]
            return {"role": "assistant", "content": [{"type": "text", "text": teks}], "stop_reason": "end_turn"}
        calls = [{"type": "tool_use", "id": f"toolu_{self.langkah:02d}{'abcdefgh'[i]}", "name": nama,
                  "input": dict(argumen)} for i, (nama, argumen) in enumerate(s["panggil"])]
        return {"role": "assistant", "content": calls, "stop_reason": "tool_use"}


def pesan_user(teks: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": teks}]}


def run_loop(model, registry: ToolRegistry, messages: list[dict], max_turns: int = 8, *, log=None) -> dict:
    """Loop model ↔ tool sampai jawaban akhir atau batas putaran; kembalikan {"messages", "turns", "status"}.

    Kunci tambahan: "jawaban" (teks atau None), "panggilan_model", "eksekusi_tool". status = "selesai" atau
    "batas putaran". Pesan mengikuti format netral gaya Anthropic: respons asisten disimpan apa adanya, lalu
    SATU pesan user berisi satu tool_result per tool_use (urutannya sama, tetapi pasangan ditentukan ID).
    """
    log = log or (lambda *_: None)
    messages = list(messages)          # salinan: daftar milik pemanggil tidak ikut berubah
    n_model = n_tool = 0
    for putaran in range(1, max_turns + 1):
        resp = model(messages, registry.schemas())
        n_model += 1
        messages.append({"role": "assistant", "content": resp["content"]})
        if resp.get("stop_reason") != "tool_use":
            teks = "".join(b.get("text", "") for b in resp["content"] if b.get("type") == "text")
            log(f"[{putaran}] model menjawab: {teks}")
            return {"messages": messages, "turns": n_model, "status": "selesai", "jawaban": teks,
                    "panggilan_model": n_model, "eksekusi_tool": n_tool}
        calls = [b for b in resp["content"] if b.get("type") == "tool_use"]
        log(f"[{putaran}] model meminta {len(calls)} tool: "
            + ", ".join(f"{c['name']}({json.dumps(c['input'], ensure_ascii=False)})" for c in calls))
        hasil = [registry.run_call(c) for c in calls]     # aplikasi yang menjalankan, bukan model
        n_tool += len(calls)
        for r in hasil:
            log(f"     {r['tool_use_id']}: is_error={r['is_error']} isi={r['content']}")
        messages.append({"role": "user", "content": hasil})
    log(f"berhenti: batas putaran ({max_turns})")
    return {"messages": messages, "turns": n_model, "status": "batas putaran", "jawaban": None,
            "panggilan_model": n_model, "eksekusi_tool": n_tool}


def _hasil(messages: list[dict], i: int = 0) -> str:
    """Isi tool_result ke-i dari pesan terakhir (dibaca model tiruan)."""
    return messages[-1]["content"][i]["content"]


def skenario(nama: str) -> tuple[str, ModelTiruan]:
    """Empat naskah acuan (R31 §7.1, kembar lab-loop-tool): A berurutan, B paralel, C error lalu pulih,
    D model terus meminta tool. Kembalikan (pertanyaan pengguna, model tiruan)."""
    if nama == "A":
        return "hewan dewi apa ?", ModelTiruan([
            {"panggil": [("cari_fakta", {"nama": "dewi", "atribut": "hewan"})]},
            {"jawab": lambda ms: f"Hewan dewi adalah {_hasil(ms)}."}])
    if nama == "B":
        return "budi dan sari tinggal di mana ?", ModelTiruan([
            {"panggil": [("cari_fakta", {"nama": "budi", "atribut": "tempat"}),
                         ("cari_fakta", {"nama": "sari", "atribut": "tempat"})]},
            {"jawab": lambda ms: f"budi tinggal di {_hasil(ms, 0)}, sari tinggal di {_hasil(ms, 1)}."}])
    if nama == "C":
        return "3 tambah 4 berapa, dan hewan rina apa ?", ModelTiruan([
            {"panggil": [("tambah", {"a": 3, "b": "empat"})]},
            {"panggil": [("tambah", {"a": 3, "b": 4})]},
            {"panggil": [("cari_fakta", {"nama": "rina", "atribut": "hewan"})]},
            {"jawab": "3 tambah 4 sama dengan 7. Data hewan rina tidak ada di dunia, jadi saya tidak menebak."}])
    if nama == "D":
        return "hewan joko apa ?", ModelTiruan([{"panggil": [("cari_fakta", {"nama": "joko", "atribut": "hewan"})]}])
    raise ValueError(f"skenario tidak dikenal: {nama}")


def ke_openai(messages: list[dict]) -> list[dict]:
    """Petakan riwayat netral (gaya Anthropic) ke item input OpenAI Responses API (R31 §3.2).

    tool_use → {"type": "function_call", "call_id", "name", "arguments": STRING JSON}
    tool_result → {"type": "function_call_output", "call_id", "output": string}
    """
    out: list[dict] = []
    for m in messages:
        blok = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for b in blok:
            if b["type"] == "text":
                out.append({"role": m["role"], "content": b["text"]})
            elif b["type"] == "tool_use":
                out.append({"type": "function_call", "call_id": b["id"], "name": b["name"],
                            "arguments": json.dumps(b["input"], ensure_ascii=False)})
            elif b["type"] == "tool_result":
                out.append({"type": "function_call_output", "call_id": b["tool_use_id"], "output": b["content"]})
    return out


# ---------------------------------------------------------------------------------------------------------------
# 5. Demo [dijalankan]: python -m llm_mini.tools   (dari folder project/)
# ---------------------------------------------------------------------------------------------------------------
_KASUS_PARITAS = {   # skema & 8 kasus R31 §7.2 (sidecar validasi_skema) + 1 kasus builder; acuan: jsonschema 4.26.0
    "skema": {"type": "object",
              "properties": {"kota": {"type": "string"},
                             "hari": {"type": "integer", "minimum": 1, "maximum": 7},
                             "satuan": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
              "required": ["kota", "hari", "satuan"], "additionalProperties": False},
    "kasus": {"benar": {"kota": "Bandung", "hari": 3, "satuan": "celsius"},
              "dua_pelanggaran": {"kota": "Bandung", "hari": "3", "satuan": "kelvin"},
              "kurang_wajib": {"kota": "Bandung"},
              "properti_asing": {"kota": "Bandung", "hari": 2, "satuan": "celsius", "jam": 9},
              "batas_atas": {"kota": "Bandung", "hari": 8, "satuan": "celsius"},
              "bool_bukan_int": {"kota": "Bandung", "hari": True, "satuan": "celsius"},
              "float_bulat": {"kota": "Bandung", "hari": 3.0, "satuan": "celsius"},
              "akar_bukan_objek": ["Bandung", 3, "celsius"],
              "tipe_dan_enum": {"kota": "Bandung", "hari": 3, "satuan": 5}},   # jsonschema: 2 error (type + enum)
}


def _demo() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    reg = buat_registri()
    for kode in "ABCD":
        teks, model = skenario(kode)
        print(f"== Skenario {kode}: {teks}")
        r = run_loop(model, reg, [pesan_user(teks)], max_turns=3 if kode == "D" else 8, log=print)
        print(f"   status={r['status']} jawaban={r['jawaban']!r} panggilan_model={r['panggilan_model']} "
              f"eksekusi_tool={r['eksekusi_tool']}")
    print("== Eksekusi langsung (aplikasi memeriksa sebelum menjalankan)")
    for nama, args in [("hapus_semua", {}), ("tambah", {"a": 3, "b": 4, "c": 1}), ("tambah", {"a": 3.0, "b": 4})]:
        print(f"   {nama}({json.dumps(args)}) -> {reg.execute(nama, args)}")
    print("== Format OpenAI untuk skenario A (arguments berupa string JSON)")
    teks, model = skenario("A")
    for item in ke_openai(run_loop(model, reg, [pesan_user(teks)])["messages"]):
        print("  ", json.dumps(item, ensure_ascii=False))
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        print("== jsonschema tidak terpasang; uji paritas dilewati")
        return
    v = Draft202012Validator(_KASUS_PARITAS["skema"])
    sama = 0
    for k, a in _KASUS_PARITAS["kasus"].items():
        mini = sorted((e["path"], e["validator"]) for e in validate_args(_KASUS_PARITAS["skema"], a))
        ref = sorted(("/".join(map(str, e.path)), e.validator) for e in v.iter_errors(a))
        sama += mini == ref
    print(f"== Paritas validator mini vs jsonschema: {sama}/{len(_KASUS_PARITAS['kasus'])} kasus identik "
          "(path + kata kunci)")


if __name__ == "__main__":
    _demo()
