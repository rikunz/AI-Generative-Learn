r"""Loop agent minimal di atas tools.py (M31): model tiruan berskenario, empat kondisi berhenti, log jejak.

Pemilik: M32 Agent · rancangan: research/R32-agent.md §3.2, §4.1, §11.2.
Antarmuka publik dari stub orchestrator (Fase 0B, 24 Des 2026) dipertahankan persis:
    HasilAgent(status, jawaban, putaran=0, jejak=[])
    jalankan_agent(model, tools, tugas, batas_putaran=10, batas_ulang=3, anggaran_token=50_000) -> HasilAgent
Dipakai M33 (harness) dan M43 (guardrail membungkus ToolRegistry.execute yang dipanggil loop ini).
Tambahan publik (tidak mengubah antarmuka stub): Langkah, ModelTiruan, perkiraan_token, simpan_jejak, STATUS.

Tingkat verifikasi: [dijalankan]. Dari folder project/:  python -m llm_mini.agent   (< 1 detik)
Uji: modules/m32-agent/code/test_agent.py (pytest, < 1 detik). Hanya pustaka standar + tools.py.

Gagasan utama modul M32: agent = model + tool + loop + kondisi berhenti. Loop-nya pendek; yang menentukan
keandalan adalah apa yang terjadi di sekelilingnya: isi konteks tiap putaran, kapan berhenti, dan jejak yang
bisa dibaca ulang. Berbeda dari run_loop M31 (berhenti hanya karena jawaban atau batas putaran), loop ini juga
berhenti bila model mengulang tool call yang sama persis dan bila perkiraan konteks melewati anggaran token.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .tools import ToolRegistry, pesan_user

STATUS = ("selesai", "batas_putaran", "pengulangan", "anggaran_token")


@dataclass
class Langkah:
    """Satu putaran trajektori (R32 §3.2). token_konteks = perkiraan token masukan pemanggilan model ini."""
    putaran: int
    pikiran: str
    tool: str | None
    argumen: dict | list | None
    hasil: str | None
    token_konteks: int


@dataclass
class HasilAgent:
    status: str
    jawaban: str | None
    putaran: int = 0
    jejak: list = field(default_factory=list)


class ModelTiruan:
    """Model tiruan berskenario untuk loop agent. BUKAN neural network: ia mengikuti naskah.

    Tiap langkah naskah: {"pikiran": "...", "tool": "nama", "argumen": {...}} (satu tool call) atau
    {"pikiran": "...", "jawaban": "..."} (jawaban akhir). Bila naskah habis, langkah terakhir diulang,
    meniru model yang macet pada satu aksi. `panjang_riwayat` mencatat jumlah pesan yang dilihat tiap pemanggilan.
    """

    def __init__(self, skenario: list[dict]):
        self.skenario = list(skenario)
        self.i = 0
        self.panjang_riwayat: list[int] = []

    def __call__(self, riwayat: list[dict], skema_tool: list[dict]) -> dict:
        self.panjang_riwayat.append(len(riwayat))
        k = self.skenario[min(self.i, len(self.skenario) - 1)]
        self.i += 1
        return dict(k)


def perkiraan_token(riwayat: list[dict]) -> int:
    """Perkiraan kasar token konteks: panjang JSON riwayat // 4. Cukup untuk menegakkan anggaran dan
    memperlihatkan pertumbuhan konteks; hitungan dengan tokenizer sungguhan ada di M27 (context_budget)."""
    return len(json.dumps(riwayat, ensure_ascii=False)) // 4


def _registri(tools: Any) -> ToolRegistry:
    """Terima ToolRegistry M31 apa adanya, atau kamus {nama: fungsi} yang dibungkus menjadi registri dengan
    skema longgar. Eksekusi selalu lewat ToolRegistry.execute: tool tak dikenal, argumen tak sah, dan exception
    menjadi teks error untuk model, bukan crash loop."""
    if isinstance(tools, ToolRegistry):
        return tools
    reg = ToolRegistry()
    for nama, fn in dict(tools).items():
        reg.register(nama, (getattr(fn, "__doc__", None) or nama).strip(), {"type": "object"})(fn)
    return reg


def _keputusan(resp: dict) -> dict:
    """Satukan dua bentuk keluaran model: keputusan agent ({"pikiran", "tool", "argumen"} atau {"jawaban"})
    dan respons gaya M31 ({"content": [blok text/tool_use], "stop_reason"}). Hasil: {"pikiran", "panggilan"}
    dengan panggilan = [(nama, argumen), ...], atau {"pikiran", "jawaban"}."""
    if "content" in resp:                                   # bentuk M31 (tools.ModelTiruan, API gaya Anthropic)
        teks = "".join(b.get("text", "") for b in resp["content"] if b.get("type") == "text")
        calls = [(b["name"], dict(b.get("input", {}))) for b in resp["content"] if b.get("type") == "tool_use"]
        if resp.get("stop_reason") != "tool_use" or not calls:
            return {"pikiran": "", "jawaban": teks}
        return {"pikiran": teks, "panggilan": calls}
    if "jawaban" in resp:
        return {"pikiran": resp.get("pikiran", ""), "jawaban": resp["jawaban"]}
    return {"pikiran": resp.get("pikiran", ""), "panggilan": [(resp["tool"], dict(resp.get("argumen", {})))]}


def jalankan_agent(model, tools: dict, tugas: str, batas_putaran: int = 10, batas_ulang: int = 3,
                   anggaran_token: int = 50_000) -> HasilAgent:
    """Jalankan loop pikir → tool call → hasil sampai salah satu kondisi berhenti terpenuhi.

    Urutan pemeriksaan tiap putaran (R32 §2.2):
      1. anggaran_token: perkiraan konteks sebelum memanggil model > anggaran → berhenti tanpa memanggil model;
      2. jawaban akhir (tanpa tool call) → 'selesai';
      3. tool call identik (nama + argumen) ke-`batas_ulang` berturut-turut → 'pengulangan', tool tidak dijalankan;
      4. selain itu harness menjalankan tool lewat ToolRegistry.execute dan menempelkan hasilnya ke riwayat.
    Bila putaran ke-`batas_putaran` selesai tanpa jawaban → 'batas_putaran' (setara MaxTurnsExceeded di SDK).
    `tools`: ToolRegistry M31 atau kamus {nama: fungsi}. `model(riwayat, skema_tool)`: lihat _keputusan.
    """
    reg = _registri(tools)
    riwayat: list[dict] = [pesan_user(tugas)]
    hasil = HasilAgent(status="batas_putaran", jawaban=None)
    terakhir, ulang = None, 0
    for putaran in range(1, batas_putaran + 1):
        tok = perkiraan_token(riwayat)
        if tok > anggaran_token:                                        # kondisi berhenti: anggaran
            hasil.status = "anggaran_token"
            break
        k = _keputusan(model(riwayat, reg.schemas()))                   # satu pemanggilan model per putaran
        if "jawaban" in k:                                              # kondisi berhenti: jawaban akhir
            riwayat.append({"role": "assistant", "content": [{"type": "text", "text": k["jawaban"]}]})
            hasil.jejak.append(Langkah(putaran, k["pikiran"], None, None, None, tok))
            hasil.status, hasil.jawaban = "selesai", k["jawaban"]
            break
        calls = k["panggilan"]
        nama = "+".join(c[0] for c in calls)
        argumen: dict | list = calls[0][1] if len(calls) == 1 else [c[1] for c in calls]
        sig = json.dumps(calls, sort_keys=True, ensure_ascii=False)
        ulang = ulang + 1 if sig == terakhir else 1
        terakhir = sig
        if ulang >= batas_ulang:                                        # kondisi berhenti: pengulangan identik
            hasil.jejak.append(Langkah(putaran, k["pikiran"], nama, argumen,
                                       f"(dihentikan: panggilan identik ke-{ulang})", tok))
            hasil.status = "pengulangan"
            break
        blok = ([{"type": "text", "text": k["pikiran"]}] if k["pikiran"] else []) + [
            {"type": "tool_use", "id": f"toolu_{putaran:02d}{'abcdefgh'[i]}", "name": n, "input": a}
            for i, (n, a) in enumerate(calls)]
        riwayat.append({"role": "assistant", "content": blok})
        keluaran = [reg.run_call(b) for b in blok if b["type"] == "tool_use"]   # harness yang menjalankan tool
        riwayat.append({"role": "user", "content": keluaran})
        teks = keluaran[0]["content"] if len(keluaran) == 1 else json.dumps([r["content"] for r in keluaran],
                                                                             ensure_ascii=False)
        hasil.jejak.append(Langkah(putaran, k["pikiran"], nama, argumen, teks, tok))
    hasil.putaran = len(hasil.jejak)                                    # = jumlah pemanggilan model
    return hasil


def simpan_jejak(hasil: HasilAgent, path: str) -> None:
    """Tulis trajektori sebagai JSON Lines: satu baris per putaran (field R32 §3.2), lalu satu baris ringkasan."""
    with open(path, "w", encoding="utf-8") as f:
        for lk in hasil.jejak:
            d = asdict(lk)
            d["konteks_masuk"] = d.pop("token_konteks")
            f.write(json.dumps({"jenis": "putaran", **d}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"jenis": "ringkasan", "status": hasil.status, "jawaban": hasil.jawaban,
                            "putaran": hasil.putaran}, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Demo [dijalankan]: python -m llm_mini.agent   (dari folder project/)
# ---------------------------------------------------------------------------------------------------------------
def _registri_demo() -> ToolRegistry:
    reg = ToolRegistry()
    kurs_tiruan = {"USD": 16250, "EUR": 17600}                       # data tiruan, bukan kurs sungguhan

    @reg.register("kurs", "Kurs rupiah untuk satu kode mata uang (data tiruan).",
                  {"type": "object", "properties": {"mata_uang": {"type": "string"}}, "required": ["mata_uang"]})
    def kurs(mata_uang: str) -> dict:
        return {"rupiah": kurs_tiruan[mata_uang.upper()]}          # KeyError untuk kode yang tidak ada

    @reg.register("cari_web", "Pencarian web tiruan; selalu mengembalikan tiga hasil yang sama.",
                  {"type": "object", "properties": {"kueri": {"type": "string"}}, "required": ["kueri"]})
    def cari_web(kueri: str) -> str:
        return "3 hasil, tanpa angka versi"

    return reg


def _demo() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from .tools import buat_registri, skenario as skenario_m31
    reg = _registri_demo()
    kasus: list[tuple[str, str, Callable, dict]] = [
        ("berhasil", "Berapa kurs USD dan EUR?", lambda: ModelTiruan([
            {"pikiran": "Ambil kurs USD.", "tool": "kurs", "argumen": {"mata_uang": "USD"}},
            {"pikiran": "Ambil kurs EUR.", "tool": "kurs", "argumen": {"mata_uang": "EUR"}},
            {"pikiran": "Dua angka sudah ada.", "jawaban": "USD Rp16.250; EUR Rp17.600 (data tiruan)."}]), {}),
        ("berputar", "Berapa kurs JPY?", lambda: ModelTiruan([
            {"pikiran": "Ambil kurs JPY.", "tool": "kurs", "argumen": {"mata_uang": "JPY"}}]), {}),
        ("batas", "Versi terbaru paket kursus-x?", lambda: ModelTiruan([
            {"pikiran": "Cari lagi.", "tool": "cari_web", "argumen": {"kueri": f"kursus-x versi {i}"}}
            for i in range(1, 20)]), {}),
        ("anggaran", "Versi terbaru paket kursus-x?", lambda: ModelTiruan([
            {"pikiran": "Cari lagi.", "tool": "cari_web", "argumen": {"kueri": f"kursus-x versi {i}"}}
            for i in range(1, 20)]), {"anggaran_token": 150}),
    ]
    for label, tugas, buat, opsi in kasus:
        h = jalankan_agent(buat(), reg, tugas, batas_putaran=6, **opsi)
        print(f"{label} -> {h.status} | putaran {h.putaran} | {h.jawaban}")
        for lk in h.jejak:
            print(f"    {lk.putaran} {lk.tool} {lk.argumen} -> {lk.hasil} | konteks ~ {lk.token_konteks}")
    teks, m31 = skenario_m31("D")          # model M31 yang terus meminta tool yang sama
    h = jalankan_agent(m31, buat_registri(), teks, batas_putaran=8)
    print(f"skenario D M31 lewat jalankan_agent -> {h.status} pada putaran {h.putaran} (run_loop M31: batas putaran)")


if __name__ == "__main__":
    _demo()
