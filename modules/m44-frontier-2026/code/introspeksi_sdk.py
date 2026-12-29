"""introspeksi_sdk.py — cek signature tiga SDK frontier tanpa memanggil API.

Tingkat verifikasi: [introspeksi]. Membuat klien dengan kunci palsu ("x"), lalu hanya membaca
inspect.signature; tidak ada permintaan jaringan.

SDK tidak terpasang di venv bersama kursus. Jalankan di venv sekali-pakai, mis.:
    uv venv .work/scratch/<peranmu>/venv && uv pip install --python <venv> openai==3.76.1 anthropic==2.25.0 google-genai==3.12.0
    <venv>/Scripts/python.exe -I code/introspeksi_sdk.py
"""
import inspect
import importlib.metadata as md

import anthropic
import openai
from google import genai
from google.genai import types

print("openai", md.version("openai"), "| anthropic", md.version("anthropic"), "| google-genai", md.version("google-genai"))
klien = {
    "OpenAI().responses.create": openai.OpenAI(api_key="x").responses.create,
    "Anthropic().messages.create": anthropic.Anthropic(api_key="x").messages.create,
    "genai.Client().models.generate_content": genai.Client(api_key="x").models.generate_content,
}
for nama, fn in klien.items():
    ps = inspect.signature(fn).parameters
    wajib = [n for n, p in ps.items() if p.default is inspect.Parameter.empty]
    ada = [k for k in ("reasoning", "output_config", "thinking", "temperature", "top_p", "top_k") if k in ps]
    print(f"{nama}: {len(ps)} parameter; wajib {wajib}; ada {ada}")
print("ReasoningEffort:", openai.types.shared.reasoning_effort.ReasoningEffort)
print("OutputConfigParam.effort:", anthropic.types.output_config_param.OutputConfigParam.__annotations__["effort"])
print("ThinkingLevel:", [m.value for m in types.ThinkingLevel])
