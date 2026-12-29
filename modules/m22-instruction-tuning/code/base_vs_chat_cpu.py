r"""Inferensi CPU SmolLM2-135M (base) vs SmolLM2-135M-Instruct + selisih bobot keduanya.  [dijalankan]

Pemilik: M22 Instruction tuning & chat. Resep: research/R22-instruction-tuning.md §4.4, §7.4, §7.5.
Model: HuggingFaceTB/SmolLM2-135M (rev 93efa2f) dan HuggingFaceTB/SmolLM2-135M-Instruct (rev 12fd25f), keduanya Apache-2.0.
Decoding greedy (do_sample=False), max_new_tokens=64, fp32, 4 thread. Satu konfigurasi per proses (≤ 3 menit).

Pemakaian (dari root proyek):
    python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py inst_chat --idx 0 8 10
    python modules/m22-instruction-tuning/code/base_vs_chat_cpu.py bobot
Konfigurasi: base_raw | inst_chat | base_chatml | ts_tanpa_gen_prompt | ts_template_gemma4 | ts_teks_mentah | bobot.
Keluaran JSON ke .work/scratch/build-M22/bvc_<konfigurasi>.json. Dengan --cek, keluaran dibandingkan dengan sidecar riset.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
# Semua path di skrip ini relatif terhadap root proyek; pindah ke sana supaya skrip juga jalan dari folder modul
# (perintah di halaman: python code/base_vs_chat_cpu.py …).
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))

import torch  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)

PROMPTS = [
    ("en", "What is the capital of France?"), ("en", "Write a short poem about the ocean."),
    ("en", "Give me three tips for staying healthy."), ("en", "Translate 'good morning' into Spanish."),
    ("en", "Explain what a computer is to a five-year-old."), ("en", "Once upon a time, a little cat"),
    ("en", "List the days of the week."), ("en", "What is 12 + 7?"), ("en", "Hi! How are you today?"),
    ("en", "Summarize: The sun is a star at the center of our solar system. It provides light and heat to Earth."),
    ("id", "Apa ibu kota Jepang?"), ("id", "Tuliskan pantun tentang hujan."),
    ("id", "Sebutkan tiga buah yang berwarna merah."), ("id", "Terjemahkan 'terima kasih' ke dalam bahasa Inggris."),
    ("id", "Jelaskan apa itu fotosintesis secara singkat."), ("id", "Pada suatu hari, seekor kancil"),
    ("id", "Berapa 5 + 4?"), ("id", "Halo! Apa kabar?"), ("id", "Buat daftar belanja untuk membuat nasi goreng."),
    ("id", "Apa bedanya kucing dan anjing?"),
]
BASE, INST = "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"
MAXN = 64
SEL = [0, 1, 2, 7, 10, 12, 13, 16, 17, 18]          # subset lab-template-salah
CHATML = ("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
          "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")


def raw(tok, p):                                     # base: teks mentah, tanpa template
    return p


def chat(tok, p):                                    # template resmi + pembuka giliran asisten
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)


def nogen(tok, p):                                   # template resmi TANPA add_generation_prompt
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=False)


def gemma4(tok, p):                                  # template model lain: penanda Gemma 4 bukan token SmolLM2
    return "<bos><|turn>user\n" + p + "<turn|>\n<|turn>model\n"


CONFIGS = {
    "base_raw": (BASE, raw, list(range(20)), "base_mentah"),
    "inst_chat": (INST, chat, list(range(20)), "instruct_template"),
    "base_chatml": (BASE, lambda tok, p: CHATML.format(p=p), list(range(20)), "base_dengan_chatml"),
    "ts_tanpa_gen_prompt": (INST, nogen, SEL, "tanpa_generation_prompt"),
    "ts_template_gemma4": (INST, gemma4, SEL, "template_gemma4"),
    "ts_teks_mentah": (INST, raw, SEL, "teks_mentah"),
}


def run(name, idxs):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id, build, all_idx, _ = CONFIGS[name]
    idxs = idxs or all_idx
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    out, t0 = [], time.time()
    for i in idxs:
        lang, p = PROMPTS[i]
        text = build(tok, p)
        enc = tok(text, return_tensors="pt", add_special_tokens=False)    # template sudah memuat penanda
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=MAXN, do_sample=False,
                               pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        new = g[0, enc["input_ids"].shape[1]:].tolist()
        stopped = len(new) > 0 and new[-1] in eos_ids
        out.append({"i": i, "lang": lang, "prompt": p, "input_text": text, "n_input": enc["input_ids"].shape[1],
                    "output": tok.decode(new, skip_special_tokens=False), "n_new": len(new), "stopped_eos": stopped})
        print(f"{name} #{i} {len(new)} token{' (berhenti)' if stopped else ''}: {out[-1]['output'][:70]!r}", flush=True)
    print(f"{name}: {len(idxs)} prompt, {time.time() - t0:.1f} dtk, eos_token_id {eos_ids}", flush=True)
    return out


def bobot():
    """‖W_inst − W_base‖_F / ‖W_base‖_F per tensor dan global, plus persentase elemen identik (bf16 → fp32)."""
    from safetensors import safe_open
    f = {}
    for key, repo in (("base", BASE), ("inst", INST)):
        snap = glob.glob(os.path.join(os.environ.get("HF_HOME", ".work/cache/hf"), "hub", "models--" + repo.replace("/", "--"), "snapshots", "*", "model.safetensors"))
        f[key] = safe_open(snap[0], framework="pt")
    names = sorted(f["base"].keys())
    num = den = 0.0
    same = total = 0
    rows = []
    for nm in names:
        a = f["base"].get_tensor(nm).float()
        b = f["inst"].get_tensor(nm).float()
        d2 = (b - a).pow(2).sum().item()
        a2 = a.pow(2).sum().item()
        num += d2
        den += a2
        same += (a == b).sum().item()
        total += a.numel()
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rows.append({"nama": nm, "shape": list(a.shape), "rel": (d2 / a2) ** 0.5, "cos": cos})
    rows.sort(key=lambda r: -r["rel"])
    res = {"n_tensor": len(names), "n_param": total, "global_rel": (num / den) ** 0.5, "persen_elemen_identik": 100.0 * same / total,
           "terbesar": rows[:3], "terkecil": rows[-1], "cos_min": min(r["cos"] for r in rows)}
    print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False, indent=1))
    return res


def cek(name, out):
    sc = json.load(open("research/data/R22-instruction-tuning.json", encoding="utf-8"))
    grp = "template_salah" if name.startswith("ts_") else "base_vs_chat"
    ref = {r["i"]: r for r in sc[grp][CONFIGS[name][3]]}
    ok = sum(1 for r in out if ref[r["i"]]["output"] == r["output"] and ref[r["i"]]["n_new"] == r["n_new"])
    print(f"cek vs sidecar riset ({grp}.{CONFIGS[name][3]}): {ok}/{len(out)} keluaran identik")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("konfigurasi", choices=sorted(CONFIGS) + ["bobot"])
    ap.add_argument("--idx", type=int, nargs="*", help="indeks prompt (default: semua untuk konfigurasi itu)")
    ap.add_argument("--cek", action="store_true", help="bandingkan dengan sidecar riset 24 Des 2026")
    a = ap.parse_args()
    os.makedirs(".work/scratch/build-M22", exist_ok=True)
    res = bobot() if a.konfigurasi == "bobot" else run(a.konfigurasi, a.idx)
    json.dump(res, open(f".work/scratch/build-M22/bvc_{a.konfigurasi}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.cek and a.konfigurasi != "bobot":
        cek(a.konfigurasi, res)
