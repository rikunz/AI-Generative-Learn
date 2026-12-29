r"""Membuat aset lab `template-chat` (assets/models/template-chat.js) dari tokenizer dan template RESMI.  [dijalankan]

Pemilik: M22 Instruction tuning & chat. Resep: research/R22-instruction-tuning.md §7.1, §7.2, §7.3.
Isi aset:
  1. render praterhitung 7 percakapan contoh × 6 template (SmolLM2, Qwen3, gpt-oss, Gemma 4, Phi-4-mini, OLMo-2)
     × kombinasi sakelar (add_generation_prompt, continue_final_message, enable_thinking): string, input_ids, offset karakter;
  2. string + token vektor uji resmi DeepSeek-V4 (encoder Python, tanpa Jinja);
  3. tokenizer SmolLM2 dalam format TXT.tok (BPE berperingkat; identik dengan transformers 5.27.1, lihat uji di bawah);
  4. contoh training untuk lab-loss-mask (mask asisten dari template training trl 1.20.0);
  5. rekaman tiga giliran untuk lab-aliran-percakapan-3d (SmolLM2 dan Qwen3, token per peran).
Template yang memakai strftime_now (gpt-oss) dirender dengan tanggal DIBEKUKAN 2026-12-24 agar sama dengan sidecar riset.

Jalankan dari root proyek (offline, memakai cache .work/cache/hf):
    .work/venv/Scripts/python.exe modules/m22-instruction-tuning/code/buat_aset_template_chat.py
Keluaran: assets/models/template-chat.js dan salinan JSON di .work/scratch/build-M22/template-chat.json
"""
from __future__ import annotations

import base64
import datetime as _dt
import gzip
import json
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", os.path.abspath(".work/cache/hf"))
sys.stdout.reconfigure(encoding="utf-8")

import regex  # noqa: E402
import transformers  # noqa: E402
import trl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.utils import chat_template_utils as ctu  # noqa: E402
from trl.chat_template_utils import get_training_chat_template  # noqa: E402

T0 = time.time()
TANGGAL_RENDER = "2026-12-24"


class _TanggalBeku(_dt.datetime):
    """strftime_now di template gpt-oss memanggil datetime.now(); dibekukan ke tanggal riset."""

    @classmethod
    def now(cls, tz=None):  # noqa: D401
        return cls(2026, 12, 24, 12, 0, 0)


ctu.datetime = _TanggalBeku   # transformers.utils.chat_template_utils: `from datetime import datetime`

ROOT = os.getcwd()
SIDECAR = json.load(open(os.path.join(ROOT, "research/data/R22-instruction-tuning.json"), encoding="utf-8"))
SC = SIDECAR["template_render"]["template"]

REPOS = {   # kunci → (repo, sha dari sidecar riset)
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "qwen3": "Qwen/Qwen3-0.6B",
    "gptoss": "openai/gpt-oss-20b",
    "gemma4": "google/gemma-4-E2B-it",
    "phi4mini": "microsoft/Phi-4-mini-instruct",
    "olmo2": "allenai/OLMo-2-1124-7B-Instruct",
}
NAMA = {"smollm2": "SmolLM2-135M-Instruct", "qwen3": "Qwen3-0.6B", "gptoss": "gpt-oss-20b", "gemma4": "Gemma 4 E2B-it",
        "phi4mini": "Phi-4-mini-instruct", "olmo2": "OLMo-2-1124-7B-Instruct"}

# ---- percakapan contoh (definisi persis dari skrip riset render_vectors.py) ----
C3 = [{"role": "system", "content": "Jawab singkat."},
      {"role": "user", "content": "Apa warna bendera Indonesia?"},
      {"role": "assistant", "content": "Merah dan putih."}]
CMULTI = [{"role": "user", "content": "Halo!"},
          {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu?"},
          {"role": "user", "content": "Berapa 2 + 3?"},
          {"role": "assistant", "content": "2 + 3 = 5."}]
CTHINK = [{"role": "user", "content": "Berapa 17 x 3?"},
          {"role": "assistant", "reasoning_content": "17 x 3 = 51.", "content": "Hasilnya 51."}]
TOOLS = [{"type": "function", "function": {"name": "cek_cuaca", "description": "Cek cuaca terkini di sebuah kota.",
          "parameters": {"type": "object", "properties": {"kota": {"type": "string", "description": "Nama kota"}}, "required": ["kota"]}}}]
CTOOL = [{"role": "user", "content": "Bagaimana cuaca di Bandung?"},
         {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "call_1", "function": {"name": "cek_cuaca", "arguments": {"kota": "Bandung"}}}]},
         {"role": "tool", "tool_call_id": "call_1", "name": "cek_cuaca", "content": "{\"suhu\": 22, \"kondisi\": \"berawan\"}"},
         {"role": "assistant", "content": "Bandung sedang berawan, 22 derajat."}]
CMIDSYS = [{"role": "system", "content": "Jawab dalam bahasa Indonesia."},
           {"role": "user", "content": "Hai."},
           {"role": "assistant", "content": "Hai juga!"},
           {"role": "system", "content": "Mulai sekarang jawab dalam bahasa Inggris."},
           {"role": "user", "content": "Apa kabar?"}]
CPREFILL = [{"role": "user", "content": "Sebutkan satu buah berwarna kuning."},
            {"role": "assistant", "content": "Buah berwarna kuning:"}]
PRESETS = {"C3": C3, "C3P": C3[:2], "CMULTI": CMULTI, "CTHINK": CTHINK, "CTOOL": CTOOL, "CMIDSYS": CMIDSYS, "CPREFILL": CPREFILL}
LABEL_PRESET = {"C3": "Tiga giliran (C3)", "C3P": "C3 tanpa jawaban", "CMULTI": "Dua pasang tanpa system", "CTHINK": "Dengan thinking",
                "CTOOL": "Panggilan tool", "CMIDSYS": "System di tengah", "CPREFILL": "Prefill"}


def offsets_of(tok, s):
    """input_ids + offset awal karakter tiap token (return_offsets_mapping), tanpa special token tambahan."""
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [a for a, _ in enc["offset_mapping"]]


def render(tok, conv, **kw):
    try:
        return tok.apply_chat_template(conv, tokenize=False, **kw), None
    except Exception as e:  # TemplateError, ValueError
        return None, f"{type(e).__name__}: {str(e).splitlines()[0][:220]}"


# ---- 1. render praterhitung ----
templates, renders = {}, {}
for key, repo in REPOS.items():
    t1 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    sha = SC[key]["sha"]
    jinja = tok.chat_template if isinstance(tok.chat_template, str) else ""
    special = {}
    for t, i in sorted(((t.content, i) for i, t in tok.added_tokens_decoder.items()), key=lambda x: x[1]):
        special[t] = i
    templates[key] = {"nama": NAMA[key], "repo": repo, "sha": sha, "lisensi": SC[key]["lisensi"].replace("license:", ""),
                      "dibuat": SC[key]["createdAt"][:10], "jinja": jinja, "nJinja": len(jinja),
                      "bos": tok.bos_token, "eos": tok.eos_token, "lenTok": len(tok)}
    out = {}
    think_opts = [None, False] if key == "qwen3" else [None, True] if key == "gemma4" else [None]
    for pname, conv in PRESETS.items():
        for ag, cf in [(False, False), (True, False), (False, True)]:
            for th in think_opts:
                kw = {"add_generation_prompt": ag, "continue_final_message": cf}
                if pname == "CTOOL":
                    kw["tools"] = TOOLS
                if th is not None:
                    kw["enable_thinking"] = th
                if ag and cf:
                    continue
                s, err = render(tok, conv, **kw)
                k = f"{pname}|{int(ag)}{int(cf)}|{'' if th is None else int(th)}"
                if err:
                    out[k] = {"err": err}
                    continue
                ids, o = offsets_of(tok, s)
                out[k] = {"s": s, "ids": ids, "o": o}
    renders[key] = out
    # tabel special token yang muncul di render (untuk legenda lab)
    used = set()
    for v in out.values():
        for i in v.get("ids", []):
            used.add(i)
    templates[key]["special"] = {t: i for t, i in special.items() if i in used or t in (tok.bos_token, tok.eos_token)}
    print(f"{key}: {len(out)} render, {time.time() - t1:.1f} dtk", flush=True)

# ---- 1b. uji paritas dengan sidecar riset (24 Des 2026) ----
CEK = {"c3_full": ("C3", "00", ""), "c3_genprompt": ("C3P", "10", ""), "multi": ("CMULTI", "00", ""), "think": ("CTHINK", "00", ""),
       "tool": ("CTOOL", "00", ""), "midsys": ("CMIDSYS", "10", ""), "prefill": ("CPREFILL", "01", "")}
n_cek = 0
for key in REPOS:
    for f, (p, fl, th) in CEK.items():
        r = renders[key][f"{p}|{fl}|{th}"]
        want = SC[key][f]
        got = r.get("s") if "s" in r else "ERROR " + r["err"]
        if want.startswith("ERROR"):
            assert got.startswith("ERROR"), (key, f, got[:80])
        else:
            assert got == want, (key, f, got[:120], want[:120])
        n_cek += 1
    assert renders[key]["C3|00|"]["ids"] == SC[key]["c3_full_ids"], key
print(f"paritas string dengan sidecar riset: {n_cek} render identik; ID C3 identik untuk 6 template")

# ---- 2. DeepSeek-V4: vektor uji resmi encoder Python (tanpa Jinja) ----
dsv = SIDECAR["deepseek_v4_vektor_resmi"]
tok_ds = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V4-Flash")
ids_ds, o_ds = offsets_of(tok_ds, dsv["output"])
templates["dsv4"] = {"nama": "DeepSeek-V4-Flash", "repo": "deepseek-ai/DeepSeek-V4-Flash", "sha": "60d8d70770c6776ff598c94bb586a859a38244f1",
                     "lisensi": "mit", "dibuat": "2026-04-22", "jinja": "", "nJinja": 0, "bos": tok_ds.bos_token, "eos": tok_ds.eos_token,
                     "lenTok": len(tok_ds), "special": {t.content: i for i, t in tok_ds.added_tokens_decoder.items() if i in set(ids_ds)},
                     "input": dsv["input"], "sumber": dsv["_sumber"]}
renders["dsv4"] = {"VEKTOR|00|": {"s": dsv["output"], "ids": ids_ds, "o": o_ds}}
print("DeepSeek-V4 vektor resmi:", len(ids_ds), "token")

# ---- 3. tokenizer SmolLM2 dalam format TXT.tok + uji kesetaraan ----
tok = AutoTokenizer.from_pretrained(REPOS["smollm2"])
tj = json.loads(tok.backend_tokenizer.to_str())
vocab = tj["model"]["vocab"]
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
special_smol = {t["content"]: t["id"] for t in tj["added_tokens"]}
inv = sorted(vocab.items(), key=lambda kv: kv[1])
assert [i for _, i in inv] == list(range(len(inv)))
order = [t.encode("utf-8") if t in special_smol else bytes(u2b[c] for c in t) for t, _ in inv]
raw = bytes(len(b) for b in order) + b"".join(order)
b64 = base64.b64encode(gzip.compress(raw, 9)).decode("ascii")
GPT2_PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
rank = {b: i for i, b in enumerate(order) if inv[i][0] not in special_smol}
pat = regex.compile(GPT2_PAT)


def bpe(piece: bytes):
    if piece in rank:
        return [rank[piece]]
    parts = [bytes([x]) for x in piece]
    while len(parts) > 1:
        best, bi = None, -1
        for i in range(len(parts) - 1):
            r = rank.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, bi = r, i
        if bi < 0:
            break
        parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
    return [rank[p] for p in parts]


def enc_smol(text):
    out = []
    for m in pat.findall(text):
        out += bpe(m.encode("utf-8"))
    return out


texts = []


def _walk(o):
    if isinstance(o, str):
        texts.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            _walk(v)
    elif isinstance(o, list):
        for v in o:
            _walk(v)


_walk(SIDECAR)
rnd = random.Random(0)
alpha = "abcdefghij  KLMN0123456789.,!?'\n\t-–é你😀"
texts += ["".join(rnd.choice(alpha) for _ in range(rnd.randint(1, 60))) for _ in range(2000)]
beda = 0
for s in texts:
    for sp in special_smol:
        s = s.replace(sp, " ")
    if enc_smol(s) != tok(s, add_special_tokens=False)["input_ids"]:
        beda += 1
print(f"tokenizer SmolLM2 format TXT.tok: {len(texts)} teks uji, beda {beda}; gzip+base64 {len(b64)} karakter")
assert beda == 0
tok_smol = {"name": "smollm2", "encoding": "smollm2", "pat": GPT2_PAT, "special": special_smol, "b64": b64, "n": len(order),
            "catatan": "BPE berperingkat (peringkat = ID, merge naik monoton); pra-tokenisasi regex GPT-2 seperti GPT2Tokenizer transformers 5.27.1"}

# ---- 4. contoh training untuk lab-loss-mask (template training trl 1.20.0) ----
tt = get_training_chat_template(tok, require_prefix_preservation=False)
DATA_ID = [
    [{"role": "user", "content": "Apa warna bendera Indonesia?"}, {"role": "assistant", "content": "Merah dan putih."}],
    [{"role": "user", "content": "Ringkas paragraf berikut dalam satu kata: Pagi itu hujan turun deras sejak subuh, jalanan di depan sekolah tergenang, dan banyak murid datang terlambat dengan seragam basah."}, {"role": "assistant", "content": "Banjir."}],
    [{"role": "user", "content": "Jelaskan cara membuat teh manis."}, {"role": "assistant", "content": "Didihkan air, seduh satu kantong teh selama tiga menit, angkat kantongnya, lalu tambahkan dua sendok teh gula dan aduk sampai larut."}],
    [{"role": "system", "content": "Jawab singkat."}, {"role": "user", "content": "Berapa 7 + 8?"}, {"role": "assistant", "content": "15."}],
    [{"role": "user", "content": "Halo!"}, {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu?"}, {"role": "user", "content": "Sebutkan dua hewan berkaki empat."}, {"role": "assistant", "content": "Kucing dan kambing."}],
]
mask_contoh = []
for nm, conv in [("C3", C3)] + [(f"ID{i + 1}", c) for i, c in enumerate(DATA_ID)]:
    o = tok.apply_chat_template(conv, chat_template=tt, return_assistant_tokens_mask=True, return_dict=True)
    s = tok.apply_chat_template(conv, tokenize=False)
    ids, offs = offsets_of(tok, s)
    assert ids == o["input_ids"], nm
    mask_contoh.append({"nama": nm, "pesan": conv, "s": s, "ids": ids, "o": offs, "mask": o["assistant_masks"]})
tot_t = sum(len(m["ids"]) - 1 for m in mask_contoh[1:])
tot_a = sum(sum(m["mask"]) for m in mask_contoh[1:])
print(f"lab-loss-mask: C3 {sum(mask_contoh[0]['mask'])}/{len(mask_contoh[0]['ids']) - 1}; lima contoh Indonesia {tot_a}/{tot_t} = {tot_a / tot_t:.4f}")

# ---- 5. rekaman tiga giliran untuk lab 3D (token per peran) ----
ALIRAN = {
    "system": "Jawab singkat.",
    "giliran": [
        {"user": "Berapa 12 + 30?", "thinking": "Puluhan: 10 + 30 = 40. Satuan: 2 + 0 = 2. Jadi 42.", "jawab": "12 + 30 = 42."},
        {"user": "Kalikan hasilnya dengan 2.", "thinking": "Hasil sebelumnya 42. 42 x 2 = 84.", "jawab": "42 x 2 = 84."},
        {"user": "Lalu kurangi 4.", "thinking": "84 - 4 = 80.", "jawab": "84 - 4 = 80."},
    ],
}


def spans(s, conv):
    """Rentang karakter isi tiap pesan (dan thinking) di string render → peran; sisanya penanda."""
    out, pos = [], 0
    for m in conv:
        for field, role in (("reasoning_content", "thinking"), ("content", m["role"])):
            txt = m.get(field)
            if not txt:
                continue
            j = s.find(txt, pos)
            if j < 0:
                continue          # isi dibuang template (mis. thinking lama)
            out.append((j, j + len(txt), "assistant" if role == "assistant" else role))
            pos = j + len(txt)
    return out


def roles_of(s, o, conv):
    sp = spans(s, conv)
    r = []
    for a in o:
        lab = "penanda"
        for x, y, ro in sp:
            if x <= a < y:
                lab = ro
                break
        r.append(lab)
    return r


def rle(lst):
    out = []
    for v in lst:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


aliran = {"percakapan": ALIRAN}
for key in ("smollm2", "qwen3"):
    tok = AutoTokenizer.from_pretrained(REPOS[key])
    hist = [{"role": "system", "content": ALIRAN["system"]}]
    prev_full = None
    turns = []
    for g in ALIRAN["giliran"]:
        hist = hist + [{"role": "user", "content": g["user"]}]
        p = tok.apply_chat_template(hist, tokenize=False, add_generation_prompt=True)
        msg = {"role": "assistant", "content": g["jawab"]}
        if key == "qwen3":
            msg["reasoning_content"] = g["thinking"]
        full = tok.apply_chat_template(hist + [msg], tokenize=False)
        ids_p, o_p = offsets_of(tok, p)
        ids_f, o_f = offsets_of(tok, full)
        assert ids_f[:len(ids_p)] == ids_p, key       # prompt adalah awalan render penuh giliran ini
        cache = 0
        if prev_full is not None:
            while cache < min(len(prev_full), len(ids_p)) and prev_full[cache] == ids_p[cache]:
                cache += 1
        roles_full = roles_of(full, o_f, hist + [msg])
        turns.append({"kirim": len(ids_p), "cache": cache, "baru": len(ids_p) - cache, "jawab": len(ids_f) - len(ids_p),
                      "peranKirim": rle(roles_full[:len(ids_p)]), "peranJawab": rle(roles_full[len(ids_p):])})
        prev_full = ids_f
        hist = hist + [msg]
    aliran[key] = turns
    print(key, "aliran:", [(t["kirim"], t["cache"], t["baru"], t["jawab"]) for t in turns])

# ---- simpan ----
aset = {
    "versi": 1, "dibuat": "2026-12-25", "tanggalRender": TANGGAL_RENDER,
    "lib": {"transformers": transformers.__version__, "trl": trl.__version__},
    "sumber": "apply_chat_template atas template resmi tiap repo HF (revisi sha di bawah), cache .work/cache/hf; strftime_now dibekukan 2026-12-24",
    "presets": PRESETS, "presetLabel": LABEL_PRESET, "tools": TOOLS,
    "templates": templates, "renders": renders, "tokSmolLM2": tok_smol, "maskContoh": mask_contoh, "aliran": aliran,
}
js = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
os.makedirs(".work/scratch/build-M22", exist_ok=True)
open(".work/scratch/build-M22/template-chat.json", "w", encoding="utf-8").write(js)
head = ("/* template-chat — render template chat resmi (6 model + vektor DeepSeek-V4), tokenizer SmolLM2 format TXT.tok,\n"
        "   contoh label mask, dan rekaman tiga giliran. Dibuat builder M22 (25 Des 2026) oleh\n"
        "   modules/m22-instruction-tuning/code/buat_aset_template_chat.py. Sumber dan lisensi: template-chat.NOTICE.md. */\n")
open("assets/models/template-chat.js", "w", encoding="utf-8").write(
    head + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\nV.assets['template-chat'] = " + js + ";\n})();\n")
print(f"tulis assets/models/template-chat.js: {os.path.getsize('assets/models/template-chat.js') / 1024:.1f} kB · total {time.time() - T0:.1f} dtk")
