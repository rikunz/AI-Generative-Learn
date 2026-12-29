"""jejak_contoh.py — jejak (trace) SATU permintaan asisten RAG + tool, dengan dua cara:
  (1) pelacak mini murni Python, untuk melihat konsepnya: trace_id, span_id, induk, waktu, atribut;
  (2) OpenTelemetry SDK + InMemorySpanExporter, memakai nama atribut konvensi GenAI.

Modul M46 (LLMOps & capstone) · tingkat verifikasi: [dijalankan] (±1 detik).
Butuh: opentelemetry-sdk 1.46.2 (sudah ada di .work/venv). Jam SIMULASI, jadi keluaran deterministik.
Nama atribut gen_ai.* ditulis sebagai STRING dari repo open-telemetry/semantic-conventions-genai
(status Development, Des 2026), bukan diimpor dari paket opentelemetry-semantic-conventions 0.67b2,
karena konstanta GEN_AI_* di paket itu sudah ditandai "moved" dan sebagian namanya lama.
Atribut berawalan app.* adalah atribut aplikasi sendiri, bukan bagian konvensi.

Jalankan dari folder modul (Windows: set PYTHONIOENCODING=utf-8 agar panah tercetak):
    python code/jejak_contoh.py
Rancangan: research/R46-llmops-capstone.md §2.4, §3.1, §4.2.
"""
import json
import os
import re
import sys
from dataclasses import dataclass, field

# Meniru OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT: NO_CONTENT (default) | SPAN_ONLY | EVENT_ONLY | SPAN_AND_EVENT
CAPTURE = os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "NO_CONTENT")
PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),      # alamat email
       (re.compile(r"\b08\d{8,11}\b"), "<telepon>")]              # nomor ponsel Indonesia 08…


def redact(text):
    """Samarkan data pribadi sebelum teks apa pun disimpan."""
    for pat, rep in PII:
        text = pat.sub(rep, text)
    return text


# ---------------------------------------------------------------- (1) pelacak mini
@dataclass
class Span:
    name: str
    span_id: int
    parent: int | None
    start: float
    end: float = 0.0
    attrs: dict = field(default_factory=dict)
    status: str = "OK"


class MiniTracer:
    """Tumpukan span + jam simulasi (ms). start() membuka span anak dari span teratas, end() menutupnya."""

    def __init__(self, trace_id="4bf92f3577b34da6a3ce929d0e0e4736"):
        self.trace_id, self.spans, self.stack, self.clock, self.next_id = trace_id, [], [], 0.0, 1

    def start(self, name, **attrs):
        s = Span(name, self.next_id, self.stack[-1].span_id if self.stack else None, self.clock, attrs=dict(attrs))
        self.next_id += 1
        self.spans.append(s)
        self.stack.append(s)
        return s

    def work(self, ms):
        self.clock += ms

    def end(self, **attrs):
        s = self.stack.pop()
        s.attrs.update(attrs)
        s.end = self.clock
        return s


def run_request(t, user_msg):
    """Satu permintaan: guardrail -> retrieval -> chat (memanggil tool) -> tool -> chat -> guardrail."""
    t.start("invoke_agent asisten-toko", **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "asisten-toko",
                                             "gen_ai.prompt.name": "asisten-toko", "gen_ai.prompt.version": "v7"})
    t.work(5)
    t.start("guardrail input"); t.work(12); t.end(**{"app.guardrail.keputusan": "lolos"})
    t.start("retrieval", **{"gen_ai.operation.name": "retrieval", "app.retrieval.indeks": "kb-produk"})
    t.work(85); t.end(**{"app.retrieval.k": 4, "app.retrieval.skor_teratas": 0.83})
    t.start("chat model-kuat", **{"gen_ai.operation.name": "chat", "gen_ai.provider.name": "penyedia-a",
                                   "gen_ai.request.model": "model-kuat", "gen_ai.request.max_tokens": 800})
    if CAPTURE != "NO_CONTENT":                     # konten hanya bila opt-in, dan tetap disamarkan
        t.stack[-1].attrs["gen_ai.input.messages"] = redact(user_msg)   # nama atribut opt-in: cek registri repo konvensi
    t.work(410); t.stack[-1].attrs["gen_ai.response.time_to_first_chunk"] = 0.41; t.work(1290)
    t.end(**{"gen_ai.usage.input_tokens": 2350, "gen_ai.usage.output_tokens": 96,
             "gen_ai.usage.cache_read.input_tokens": 1800, "gen_ai.response.finish_reasons": ["tool_call"]})
    t.start("execute_tool cek_ongkir", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "cek_ongkir"})
    t.work(230); t.end(**{"app.tool.status": "ok"})
    t.start("chat model-kuat", **{"gen_ai.operation.name": "chat", "gen_ai.provider.name": "penyedia-a",
                                   "gen_ai.request.model": "model-kuat"})
    t.work(380); t.stack[-1].attrs["gen_ai.response.time_to_first_chunk"] = 0.38; t.work(2100)
    t.end(**{"gen_ai.usage.input_tokens": 2510, "gen_ai.usage.output_tokens": 210,
             "gen_ai.usage.cache_read.input_tokens": 2300, "gen_ai.response.finish_reasons": ["stop"]})
    t.start("guardrail output"); t.work(15); t.end(**{"app.guardrail.keputusan": "lolos"})
    t.work(3); t.end(**{"app.umpan_balik": None})


def cost_usd(s, pin=4.00, pout=20.00, read_mult=0.05):
    """Biaya satu span chat; harga per 1 juta token (contoh: Opus 5.6 $4/$20, baca cache 0,05×; 24 Des 2026)."""
    a = s.attrs
    tin, tout = a.get("gen_ai.usage.input_tokens", 0), a.get("gen_ai.usage.output_tokens", 0)
    cached = a.get("gen_ai.usage.cache_read.input_tokens", 0)
    return ((tin - cached) * pin + cached * pin * read_mult + tout * pout) / 1e6


t = MiniTracer()
run_request(t, "Halo, kirim ke budi@contoh.id ya, nomor saya 081234567890. Ongkir ke Medan berapa?")
print("(1) pelacak mini — trace", t.trace_id)
depth = {}
for s in t.spans:
    depth[s.span_id] = 0 if s.parent is None else depth[s.parent] + 1
    print(f"{'  ' * depth[s.span_id]}{s.name:<28} {s.start:7.0f} → {s.end:7.0f} ms  ({s.end - s.start:6.0f} ms)")
llm = [s for s in t.spans if s.attrs.get("gen_ai.operation.name") == "chat"]
root = t.spans[0]
total = root.end - root.start
di_model = sum(s.end - s.start for s in llm)
print(f"total {total:.0f} ms | waktu di model {di_model:.0f} ms ({di_model / total:.1%}) | "
      f"token masuk {sum(s.attrs['gen_ai.usage.input_tokens'] for s in llm)} keluar {sum(s.attrs['gen_ai.usage.output_tokens'] for s in llm)} | "
      f"biaya ${sum(cost_usd(s) for s in llm):.5f}")
print("konten dicatat?", any("gen_ai.input.messages" in s.attrs for s in t.spans), "| redaksi contoh:", redact("budi@contoh.id / 081234567890"))

# ---------------------------------------------------------------- (2) OpenTelemetry SDK
from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.resources import Resource  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.sdk.trace.id_generator import IdGenerator  # noqa: E402


class FixedIds(IdGenerator):
    """ID deterministik supaya keluaran bisa diuji (produksi memakai ID acak bawaan)."""

    def __init__(self):
        self.n = 0

    def generate_span_id(self):
        self.n += 1
        return self.n

    def generate_trace_id(self):
        return 0x4bf92f3577b34da6a3ce929d0e0e4736


exp = InMemorySpanExporter()                         # produksi: exporter OTLP + BatchSpanProcessor
prov = TracerProvider(id_generator=FixedIds(), resource=Resource.create({"service.name": "asisten-toko"}))
prov.add_span_processor(SimpleSpanProcessor(exp))    # tanpa processor, span dibuat tetapi tidak diekspor
tr = prov.get_tracer("jejak_contoh", "0.1")
T0 = 1_766_534_400_000_000_000                       # waktu awal tetap (nanodetik epoch)


def ns(ms):
    return T0 + int(ms * 1e6)


ctx_of, otel = {}, {}
for s in t.spans:                                    # putar ulang span mini ke OpenTelemetry
    kind = trace.SpanKind.CLIENT if s.attrs.get("gen_ai.operation.name") == "chat" else trace.SpanKind.INTERNAL
    sp = tr.start_span(s.name, context=ctx_of.get(s.parent), kind=kind, start_time=ns(s.start),
                       attributes={k: v for k, v in s.attrs.items() if v is not None})
    ctx_of[s.span_id] = trace.set_span_in_context(sp)   # konteks induk untuk span anak
    otel[s.span_id] = sp
for s in reversed(t.spans):                          # anak ditutup sebelum induk
    otel[s.span_id].end(end_time=ns(s.end))
spans = exp.get_finished_spans()                     # urutan = urutan SELESAI, bukan mulai
print("\n(2) OpenTelemetry: span diekspor", len(spans), "| urutan selesai:", [format(sp.context.span_id, "x") for sp in spans])
for sp in sorted(spans, key=lambda x: x.start_time):
    par = format(sp.parent.span_id, "016x")[-4:] if sp.parent else "----"
    print(f"  {format(sp.context.span_id, '016x')[-4:]} ← {par}  {sp.kind.name:<8} {sp.name:<26} "
          f"{(sp.end_time - sp.start_time) / 1e6:6.0f} ms  model={sp.attributes.get('gen_ai.request.model', '-')}")
first_chat = next(sp for sp in sorted(spans, key=lambda x: x.start_time) if sp.name.startswith("chat"))
print("  atribut span chat pertama:", json.dumps(dict(first_chat.attributes), ensure_ascii=False))
print("  trace_id:", format(first_chat.context.trace_id, "032x"), "| resource:", dict(first_chat.resource.attributes).get("service.name"))
