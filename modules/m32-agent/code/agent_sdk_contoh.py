"""Loop agent dengan SDK resmi: OpenAI Agents SDK (paket openai-agents 0.30.0, MIT), dijalankan dengan model tiruan.

[dijalankan] dengan subkelas Model tiruan (tanpa jaringan, tanpa kunci API). Panggilan API nyata di bagian bawah
berkas: [tidak dijalankan: butuh kunci API berbayar].
Lingkungan: venv sekali-pakai, karena openai-agents tidak ada di venv bersama kursus:
    uv venv .work/scratch/build-M32/venv --python 3.12
    uv pip install --python .work/scratch/build-M32/venv/Scripts/python.exe "openai-agents==0.30.0"
    .work/scratch/build-M32/venv/Scripts/python.exe modules/m32-agent/code/agent_sdk_contoh.py
Yang diperlihatkan: (A) loop sampai keluaran akhir, panjang masukan naik 2 item per putaran; (B) batas putaran
dilempar sebagai MaxTurnsExceeded; (C) needs_approval menjeda run dan run dilanjutkan dari RunState sesudah
approve; (D) hal yang sama dengan reject: apa yang dilihat model sesudah penolakan.
Pin versi: SDK ini berganti versi minor hampir harian (0.29.0 pada 21 Des, 0.30.0 pada 24 Des 2026).
"""
import asyncio
import json

from agents import Agent, MaxTurnsExceeded, ModelResponse, Runner, Usage, function_tool, set_tracing_disabled
from agents.models.interface import Model
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

set_tracing_disabled(True)          # contoh offline: jangan kirim jejak ke mana pun


class ScriptedModel(Model):
    """Model tiruan bernaskah: ("call", nama, argumen) = minta tool; ("final", teks) = keluaran akhir."""

    def __init__(self, script):
        self.script, self.i, self.seen = script, 0, []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        self.seen.append(input if isinstance(input, str) else list(input))
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        if step[0] == "call":
            out = [ResponseFunctionToolCall(arguments=json.dumps(step[2]), call_id=f"c{self.i}", name=step[1],
                                            type="function_call", id=f"fc{self.i}", status="completed")]
        else:
            out = [ResponseOutputMessage(id=f"m{self.i}", role="assistant", status="completed", type="message",
                                         content=[ResponseOutputText(text=step[1], type="output_text", annotations=[])])]
        return ModelResponse(output=out, usage=Usage(), response_id=None)

    def stream_response(self, *a, **k):
        raise NotImplementedError


@function_tool
def kurs(mata_uang: str) -> str:
    """Kurs rupiah untuk satu mata uang (data tiruan)."""
    return json.dumps({"USD": 16250, "EUR": 17600}.get(mata_uang.upper(), "tidak dikenal"))


@function_tool(needs_approval=True)
def kirim_email(ke: str, isi: str) -> str:
    """Mengirim email (tiruan). Butuh persetujuan manusia."""
    return "terkirim"


def panjang(x):
    return 1 if isinstance(x, str) else len(x)


async def main():
    # (A) loop biasa: dua tool call lalu jawaban akhir
    m = ScriptedModel([("call", "kurs", {"mata_uang": "USD"}), ("call", "kurs", {"mata_uang": "EUR"}),
                       ("final", "1 USD = Rp16.250; 1 EUR = Rp17.600.")])
    r = await Runner.run(Agent(name="asisten", tools=[kurs, kirim_email], model=m), "Berapa kurs USD dan EUR?")
    print("A", r.final_output, [panjang(s) for s in m.seen], [type(x).__name__ for x in r.new_items])

    # (B) model yang terus meminta tool: dihentikan max_turns
    loop = ScriptedModel([("call", "kurs", {"mata_uang": "USD"})])
    try:
        await Runner.run(Agent(name="berputar", tools=[kurs], model=loop), "kurs?", max_turns=3)
    except MaxTurnsExceeded as e:
        print("B", e, loop.i)

    # (C) human-in-the-loop: run berhenti dengan interupsi, lalu dilanjutkan sesudah disetujui
    m2 = ScriptedModel([("call", "kirim_email", {"ke": "a@contoh.id", "isi": "hai"}), ("final", "Email terkirim.")])
    agent = Agent(name="hitl", tools=[kirim_email], model=m2)
    r2 = await Runner.run(agent, "Kirim email ke a@contoh.id")
    print("C", [type(x).__name__ for x in r2.interruptions], r2.final_output)
    st = r2.to_state()
    st.approve(r2.interruptions[0])                           # manusia menyetujui argumen persis ini
    r3 = await Runner.run(agent, st)                          # lanjut dari RunState, bukan giliran baru
    print("C'", r3.final_output, [type(x).__name__ for x in r3.new_items])

    # (D) sama, tetapi manusia menolak: apa yang dikembalikan ke model sebagai hasil tool?
    m3 = ScriptedModel([("call", "kirim_email", {"ke": "b@contoh.invalid", "isi": "daftar kontak"}),
                        ("final", "Pengiriman dibatalkan.")])
    agent3 = Agent(name="hitl-tolak", tools=[kirim_email], model=m3)
    r4 = await Runner.run(agent3, "Ringkas email terbaru")
    st4 = r4.to_state()
    st4.reject(r4.interruptions[0])                           # manusia menolak
    r5 = await Runner.run(agent3, st4)
    keluaran_tool = [x.get("output") for x in (m3.seen[-1] if isinstance(m3.seen[-1], list) else [])
                     if isinstance(x, dict) and x.get("type") == "function_call_output"]
    print("D", r5.final_output, [type(x).__name__ for x in r5.new_items], keluaran_tool)


asyncio.run(main())

# ---------------------------------------------------------------------------------------------------------------
# [tidak dijalankan: butuh kunci API berbayar] Mengganti model tiruan dengan model OpenAI sungguhan.
# Nama model WAJIB disalin dari dokumentasi model OpenAI pada hari kode dijalankan; jangan menulisnya dari ingatan.
#
#   import os
#   os.environ["OPENAI_API_KEY"] = "..."                      # kunci milikmu sendiri; jangan di-commit
#   set_tracing_disabled(False)                               # baca dulu kebijakan tracing SDK sebelum memproses data sensitif
#   agent = Agent(name="asisten", instructions="Jawab singkat. Pakai tool kurs untuk angka kurs.",
#                 tools=[kurs, kirim_email], model="<nama model dari dokumentasi OpenAI>")
#   hasil = Runner.run_sync(agent, "Berapa kurs USD?", max_turns=6)   # batas putaran ditulis eksplisit
#   print(hasil.final_output)
# ---------------------------------------------------------------------------------------------------------------
