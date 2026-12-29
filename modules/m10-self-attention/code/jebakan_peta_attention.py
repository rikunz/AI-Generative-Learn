"""Jebakan peta attention di transformers v5 dan mengapa BertViz tidak bisa dipakai offline.

[dijalankan] ±10 detik di CPU (inferensi GPT-2 small, bukan training). Jalankan dari folder modules/m10-self-attention/:
    set HF_HUB_OFFLINE=1
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\jebakan_peta_attention.py

Yang ditunjukkan (transformers 5.27.1, bertviz 1.4.1):
  1. model default (sdpa) + output_attentions=True → tuple kosong;
  2. tiga jalan keluar: attn_implementation="eager", set_attn_implementation("eager"), from_pretrained(output_attentions=True);
  3. BertViz yang diberi tuple kosong gagal dengan pesan yang tidak menyebut sebabnya;
  4. HTML BertViz memuat pustaka dari cdnjs → butuh internet.
"""
from __future__ import annotations

import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

MODEL, REVISI = "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"
torch.set_num_threads(4)
hf_logging.disable_progress_bar()


def jumlah_peta(model, ids):
    with torch.no_grad():
        return len(model(ids, output_attentions=True).attentions)


if __name__ == "__main__":
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISI)
    ids = torch.tensor([[tok.eos_token_id] + tok("When Mary and John went to the store, John gave a drink to")["input_ids"]])

    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISI).eval()
    print(f"1. default: attn_implementation = {m.config._attn_implementation!r}, len(attentions) = {jumlah_peta(m, ids)}")
    m.set_attn_implementation("eager")
    print(f"2a. sesudah set_attn_implementation('eager'): len(attentions) = {jumlah_peta(m, ids)}")
    m2 = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISI, output_attentions=True).eval()
    print(f"2b. from_pretrained(output_attentions=True): attn_implementation = {m2.config._attn_implementation!r}")
    m3 = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISI, attn_implementation="eager").eval()
    with torch.no_grad():
        att = m3(ids, output_attentions=True).attentions
    print(f"2c. attn_implementation='eager': {len(att)} tensor, shape {tuple(att[0].shape)}; "
          f"head 9.9, ' to' → ' Mary' = {att[9][0, 9, -1, 2].item():.3f}")

    from bertviz import head_view
    tokens = tok.convert_ids_to_tokens(ids[0])
    try:
        head_view((), tokens, html_action="return")
    except RuntimeError as e:
        print(f"3. head_view dengan tuple kosong → RuntimeError: {e}")
    html = head_view(att, tokens, html_action="return").data
    cdn = sorted(set(re.findall(r"https://cdnjs\.cloudflare\.com/[^\"' ]+", html)))
    print(f"4. head_view eager: {len(html):,} karakter HTML; pustaka dari internet:")
    for u in cdn:
        print("   ", u)
    print(f"selesai {time.time() - t0:.1f} s")
