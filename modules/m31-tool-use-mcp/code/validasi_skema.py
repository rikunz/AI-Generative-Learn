r"""Contoh wajib M31: tiga argumen, dua pelanggaran.  [dijalankan] jsonschema 4.26.0, < 1 dtk.

Model menulis argumen tool call {"kota": "Bandung", "hari": "3", "satuan": "kelvin"} untuk skema prakiraan cuaca.
Aplikasi memvalidasinya sebelum menjalankan apa pun. Jebakan yang ditunjukkan:
  * jsonschema.validate hanya melempar SATU error (dipilih best_match), sedangkan iter_errors memberi semuanya;
  * 3.0 sah sebagai "integer" (angka tanpa bagian pecahan), True tidak sah;
  * "format" tidak diperiksa tanpa format_checker.
"""
import importlib.metadata
import sys

from jsonschema import Draft202012Validator, ValidationError, validate

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SKEMA = {
    "type": "object",
    "properties": {
        "kota": {"type": "string", "description": "Nama kota di Indonesia, mis. Bandung"},
        "hari": {"type": "integer", "minimum": 1, "maximum": 7, "description": "Jumlah hari prakiraan"},
        "satuan": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    "required": ["kota", "hari", "satuan"],
    "additionalProperties": False,
}
ARG = {"kota": "Bandung", "hari": "3", "satuan": "kelvin"}

v = Draft202012Validator(SKEMA)                       # buat validator sekali, pakai berkali-kali
errs = sorted(v.iter_errors(ARG), key=lambda e: list(e.path))
print("jumlah error:", len(errs))
for e in errs:
    print(" ", "/".join(map(str, e.path)) or "(akar)", "|", e.validator, "|", e.message)

try:
    validate(ARG, SKEMA)                              # gaya tutorial: hanya satu error yang terlihat
except ValidationError as e:
    print("validate() hanya melempar satu:", e.message)

for arg in ({"kota": "Bandung", "hari": 3.0, "satuan": "celsius"}, {"kota": "Bandung", "hari": True, "satuan": "celsius"}):
    print(f"hari={arg['hari']!r}: {len(list(v.iter_errors(arg)))} error")

TGL = {"type": "string", "format": "date"}
print("format tanpa checker:", len(list(Draft202012Validator(TGL).iter_errors("besok"))), "error | dengan checker:",
      len(list(Draft202012Validator(TGL, format_checker=Draft202012Validator.FORMAT_CHECKER).iter_errors("besok"))), "error")
print("jsonschema", importlib.metadata.version("jsonschema"))
