r"""Merender percakapan dengan template chat model nyata: string, token, BatchEncoding, dan label mask asisten.  [dijalankan]

Pemilik: M22 Instruction tuning & chat. Rancangan: research/R22-instruction-tuning.md §4.1, §11.2.
Pustaka: transformers 5.27.1, trl 1.20.0 (template training ber-{% generation %}). Offline dengan cache .work/cache/hf.

Pemakaian (dari folder modul ini):
    python code/render_template.py --model smollm2 --conv c3 --mask      # satu template, satu percakapan
    python code/render_template.py --model gptoss --conv c3p --gen       # prompt dengan add_generation_prompt
    python code/render_template.py --tabel                               # tabel jumlah token C3 untuk enam template
    python code/render_template.py --paritas                             # render_chatml llm_mini == apply_chat_template SmolLM2
Template gpt-oss menyisipkan tanggal hari ini (strftime_now); angka token dihitung pada tanggal saat skrip dijalankan.
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "project"))

from transformers import AutoTokenizer  # noqa: E402
from trl.chat_template_utils import get_training_chat_template  # noqa: E402

MODELS = {
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct", "qwen3": "Qwen/Qwen3-0.6B", "gptoss": "openai/gpt-oss-20b",
    "gemma4": "google/gemma-4-E2B-it", "phi4mini": "microsoft/Phi-4-mini-instruct", "olmo2": "allenai/OLMo-2-1124-7B-Instruct",
}
C3 = [{"role": "system", "content": "Jawab singkat."},
      {"role": "user", "content": "Apa warna bendera Indonesia?"},
      {"role": "assistant", "content": "Merah dan putih."}]
CONVS = {
    "c3": C3, "c3p": C3[:2],
    "multi": [{"role": "user", "content": "Halo!"}, {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu?"},
              {"role": "user", "content": "Berapa 2 + 3?"}, {"role": "assistant", "content": "2 + 3 = 5."}],
    "think": [{"role": "user", "content": "Berapa 17 x 3?"},
              {"role": "assistant", "reasoning_content": "17 x 3 = 51.", "content": "Hasilnya 51."}],
    "midsys": [{"role": "system", "content": "Jawab dalam bahasa Indonesia."}, {"role": "user", "content": "Hai."},
               {"role": "assistant", "content": "Hai juga!"},
               {"role": "system", "content": "Mulai sekarang jawab dalam bahasa Inggris."}, {"role": "user", "content": "Apa kabar?"}],
}


def show(key, conv_name, gen=False, mask=False):
    tok = AutoTokenizer.from_pretrained(MODELS[key])
    conv = CONVS[conv_name]
    try:
        s = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=gen)      # string
    except Exception as e:                                                               # mis. TemplateError Qwen3.5
        print(f"{key}: {type(e).__name__}: {e}")
        return
    enc = tok.apply_chat_template(conv, add_generation_prompt=gen)                       # default v5: BatchEncoding
    print(f"== {key} · {conv_name} · add_generation_prompt={gen}")
    print(repr(s))
    print(f"{len(s)} karakter · {type(enc).__name__} {list(enc.keys())} · {len(enc['input_ids'])} token")
    print(tok.convert_ids_to_tokens(enc["input_ids"]))
    if mask:
        tt = get_training_chat_template(tok, require_prefix_preservation=False)          # template ber-{% generation %}
        out = tok.apply_chat_template(conv, chat_template=tt, return_assistant_tokens_mask=True, return_dict=True)
        ids, m = out["input_ids"], out["assistant_masks"]
        labels = [t if k else -100 for t, k in zip(ids, m)]
        print(f"mask asisten: {sum(m)} token dilatih dari {len(ids)} (target {len(ids) - 1}; porsi {sum(m) / (len(ids) - 1):.4f})")
        print("token dilatih:", tok.convert_ids_to_tokens([t for t, k in zip(ids, m) if k]))
        print("labels:", labels)


def tabel():
    print(f"{'template':10s} {'C3':>4s} {'prompt':>6s} {'dilatih':>7s}")
    for key, repo in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        n_full = len(tok.apply_chat_template(C3)["input_ids"])
        n_gen = len(tok.apply_chat_template(C3[:2], add_generation_prompt=True)["input_ids"])
        try:
            tt = get_training_chat_template(tok, require_prefix_preservation=False)
            n_tr = sum(tok.apply_chat_template(C3, chat_template=tt, return_assistant_tokens_mask=True, return_dict=True)["assistant_masks"])
        except ValueError:                                                               # OLMo-2: tidak bisa ditambal trl
            n_tr = "—"
        print(f"{key:10s} {n_full:4d} {n_gen:6d} {str(n_tr):>7s}")


def paritas():
    from llm_mini.chat_template import render, render_chatml
    tok = AutoTokenizer.from_pretrained(MODELS["smollm2"])
    tt = get_training_chat_template(tok, require_prefix_preservation=False)
    data = [   # lima percakapan Indonesia di lab-loss-mask (aset template-chat, maskContoh ID1..ID5)
        [{"role": "user", "content": "Apa warna bendera Indonesia?"}, {"role": "assistant", "content": "Merah dan putih."}],
        [{"role": "user", "content": "Ringkas paragraf berikut dalam satu kata: Pagi itu hujan turun deras sejak subuh, jalanan di depan sekolah tergenang, dan banyak murid datang terlambat dengan seragam basah."},
         {"role": "assistant", "content": "Banjir."}],
        [{"role": "user", "content": "Jelaskan cara membuat teh manis."},
         {"role": "assistant", "content": "Didihkan air, seduh satu kantong teh selama tiga menit, angkat kantongnya, lalu tambahkan dua sendok teh gula dan aduk sampai larut."}],
        [{"role": "system", "content": "Jawab singkat."}, {"role": "user", "content": "Berapa 7 + 8?"}, {"role": "assistant", "content": "15."}],
        [{"role": "user", "content": "Halo!"}, {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu?"},
         {"role": "user", "content": "Sebutkan dua hewan berkaki empat."}, {"role": "assistant", "content": "Kucing dan kambing."}]]
    ok = 0
    for c in data:
        same_str = render_chatml(c) == tok.apply_chat_template(c, tokenize=False)
        ids, labels = render(c, tok)                                                     # mask manual dari offset
        ref = tok.apply_chat_template(c, chat_template=tt, return_assistant_tokens_mask=True, return_dict=True)
        same_mask = ids == ref["input_ids"] and [int(x != -100) for x in labels] == ref["assistant_masks"]
        ok += same_str and same_mask
        print(f"string sama: {same_str} · mask manual == trl {{% generation %}}: {same_mask} · dilatih {sum(x != -100 for x in labels)}")
    print(f"paritas llm_mini.chat_template vs SmolLM2 resmi: {ok}/{len(data)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="smollm2", choices=sorted(MODELS))
    ap.add_argument("--conv", default="c3", choices=sorted(CONVS))
    ap.add_argument("--gen", action="store_true", help="add_generation_prompt=True")
    ap.add_argument("--mask", action="store_true", help="tampilkan label mask asisten (template training trl)")
    ap.add_argument("--tabel", action="store_true")
    ap.add_argument("--paritas", action="store_true")
    a = ap.parse_args()
    if a.tabel:
        tabel()
    elif a.paritas:
        paritas()
    else:
        show(a.model, a.conv, a.gen, a.mask)
