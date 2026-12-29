r"""Mode ketat = constrained decoding: token mana yang ditutup untuk skema tool M31?  [dijalankan] xgrammar 0.2.9.

Tanpa model bahasa. Vocabulary mainan 60 token (karakter tunggal + beberapa token multi-karakter seperti
'"kota"' dan '"kelvin"'). xgrammar mengompilasi JSON Schema menjadi grammar, lalu di tiap langkah mengisi bitmask:
bit i = 1 berarti token i boleh dipilih. Dengan any_whitespace=False pemisahnya tetap ': ' dan ', '.
Skrip berjalan di sepanjang argumen kanonik {"kota": "Bandung", "hari": 3, "satuan": "celsius"} dan mencetak
token yang diizinkan di tiap langkah (sama dengan sidecar R31 mask_mode_ketat dan kembar JS di lab-validasi-skema).
Kartu xgrammar.TokenizerInfo dan xgrammar.GrammarCompiler milik M26 (s-structured).
"""
import json
import sys

import xgrammar as xgr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SKEMA = {
    "type": "object",
    "properties": {
        "kota": {"type": "string"},
        "hari": {"type": "integer", "minimum": 1, "maximum": 7},
        "satuan": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    "required": ["kota", "hari", "satuan"],
    "additionalProperties": False,
}
chars = list('{}[]:," ') + list("0123456789-.") + list("abcdefghijklmnopqrstuvwxyzBK")
multi = ['"kota"', '"hari"', '"satuan"', '"celsius"', '"fahrenheit"', '"kelvin"', '"Bandung"', '": ', ', "', "true", "null"]
VOCAB = chars + multi + ["</s>"]                       # 60 token; id terakhir = token akhir
ti = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, vocab_size=len(VOCAB), stop_token_ids=[len(VOCAB) - 1])
cg = xgr.GrammarCompiler(ti).compile_json_schema(json.dumps(SKEMA), any_whitespace=False)
m = xgr.GrammarMatcher(cg)
bm = xgr.allocate_token_bitmask(1, ti.vocab_size)


def diizinkan() -> list[str]:
    m.fill_next_token_bitmask(bm)
    words = bm[0].tolist()
    return [VOCAB[i] for i in range(len(VOCAB)) if (words[i // 32] >> (i % 32)) & 1]


JALUR = ['{', '"kota"', ':', ' ', '"Bandung"', ',', ' ', '"hari"', ':', ' ', '3', ',', ' ', '"satuan"', ':', ' ',
         '"celsius"', '}']
prefix, langkah = "", {}
for tok in JALUR + [None]:
    ok = diizinkan()
    langkah[prefix] = ok
    print(f"{prefix!r:52s} -> {len(ok):2d}/60 {ok}")
    if tok is None:
        break
    assert m.accept_token(VOCAB.index(tok)), tok
    prefix += tok
sesudah_satuan = langkah['{"kota": "Bandung", "hari": 3, "satuan": ']
print('"kelvin" diizinkan sesudah "satuan": ?', '"kelvin"' in sesudah_satuan, "| langkah:", len(langkah))
