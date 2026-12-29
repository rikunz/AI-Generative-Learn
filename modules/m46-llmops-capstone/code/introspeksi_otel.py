"""introspeksi_otel.py — cek versi dan signature API OpenTelemetry yang dipakai jejak_contoh.py.

Modul M46 · tingkat verifikasi: [introspeksi] (impor + inspect.signature; tidak mengirim jejak ke mana pun).
Jalankan dari folder modul:  python code/introspeksi_otel.py
"""
import importlib.metadata as md
import inspect

import opentelemetry.semconv._incubating.attributes.gen_ai_attributes as ga
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Tracer, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

for p in ("opentelemetry-api", "opentelemetry-sdk", "opentelemetry-semantic-conventions"):
    print(p, md.version(p))
for nama, f in [("TracerProvider", TracerProvider.__init__), ("Tracer.start_span", Tracer.start_span),
                ("InMemorySpanExporter", InMemorySpanExporter.__init__), ("SimpleSpanProcessor", SimpleSpanProcessor.__init__),
                ("trace.set_span_in_context", trace.set_span_in_context), ("Resource.create", Resource.create)]:
    sig = str(inspect.signature(f)).replace("opentelemetry.", "").replace("collections.abc.", "")
    print(f"{nama}{sig[:150]}{'…' if len(sig) > 150 else ''}")
# paket semconv lama: konstanta GEN_AI_* masih ada tetapi ditandai "moved"
consts = [k for k in dir(ga) if k.startswith("GEN_AI_")]
print("konstanta GEN_AI_* di paket semconv:", len(consts))
print("GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS =", getattr(ga, "GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS", None))
print("ada GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS?", hasattr(ga, "GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS"))
