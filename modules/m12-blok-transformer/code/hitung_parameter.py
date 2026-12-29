r"""Hitung parameter dan FLOPs dari config, lalu cocokkan dengan jumlah nyata.

Modul M12 · bagian s-hitung-parameter · rumus yang sama dengan lab-kalkulator-param.
Tingkat verifikasi: [dijalankan] (tanpa training; GPT-2 acak hanya untuk menghitung parameter dan FLOPs).

Sumber angka:
  * config.json dari cache Hugging Face lokal (HF_HOME) — atau unduh bila --online;
  * header model.safetensors GPT-2 dan SmolLM2-135M di cache (jumlah elemen tersimpan);
  * model.safetensors.index.json Llama-3.1-8B dan Mistral-7B-v0.3 ("total_size" byte bf16 ÷ 2);
  * angka resmi safetensors.total dari https://huggingface.co/api/models/<repo>, dicatat riset R12 pada 24 Des 2026
    (huggingface.co tidak terjangkau dari mesin pembuat pada 25 Des 2026, jadi angka API disalin, bukan diambil ulang).

Pemakaian (dari folder modul):  python code/hitung_parameter.py [--online] [--tanpa-flops]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parent))

# repo config, angka resmi (API HF safetensors.total, 24 Des 2026), catatan
PRESET = [
    ("openai-community/gpt2", 124_439_808, "dari shape tensor + num_parameters() (metadata safetensors: 137.022.720)"),
    ("HuggingFaceTB/SmolLM2-135M", 134_515_008, "API safetensors.total"),
    ("Qwen/Qwen3-0.6B", 596_049_920, "unik; API safetensors.total = 751.632.384 karena lm_head disimpan walau tied"),
    ("unsloth/Meta-Llama-3.1-8B", 8_030_261_248, "config dari mirror; total dari API repo resmi meta-llama/Llama-3.1-8B"),
    ("mistralai/Mistral-7B-v0.3", 7_248_023_552, "API safetensors.total"),
    ("allenai/OLMo-2-1124-7B", 7_298_617_344, "API safetensors.total (F32)"),
    ("Qwen/Qwen3-8B", 8_190_735_360, "API safetensors.total"),
]


def hitung(c: dict) -> dict:
    """Rumus §2.6 (sama dengan calc() di lab-kalkulator-param). Mengembalikan rincian per bagian."""
    gpt2 = c.get("model_type") == "gpt2"
    d = c.get("n_embd") or c["hidden_size"]
    L = c.get("n_layer") or c["num_hidden_layers"]
    H = c.get("n_head") or c["num_attention_heads"]
    KV = c.get("num_key_value_heads") or H
    hd = c.get("head_dim") or d // H
    V = c["vocab_size"]
    dff = (c.get("n_inner") or 4 * d) if gpt2 else c["intermediate_size"]
    tied = c.get("tie_word_embeddings", True)
    bias = gpt2 or c.get("attention_bias", False)
    attn = d * H * hd + 2 * d * KV * hd + H * hd * d + ((H * hd + 2 * KV * hd + d) if bias else 0)
    ffn = (2 * d * dff + dff + d) if gpt2 else 3 * d * dff               # GPT-2: 2 matriks + bias; Llama: SwiGLU tanpa bias
    norm = 2 * (2 * d if gpt2 else d)                                    # LayerNorm γ+β, RMSNorm γ saja
    qk = {"qwen3": 2 * hd, "olmo2": H * hd + KV * hd}.get(c.get("model_type"), 0)   # QK-norm per head / atas seluruh proyeksi
    emb, pos = V * d, (c.get("n_positions", 0) * d if gpt2 else 0)
    total = emb + pos + L * (attn + ffn + norm + qk) + (2 * d if gpt2 else d) + (0 if tied else V * d)
    return dict(d=d, L=L, H=H, KV=KV, hd=hd, V=V, dff=dff, tied=tied, attn=L * attn, ffn=L * ffn, emb=emb, pos=pos,
                unemb=0 if tied else V * d, norms=L * norm + (2 * d if gpt2 else d), qk=L * qk, total=total,
                lin=L * (d * H * hd + 2 * d * KV * hd + H * hd * d + (2 if gpt2 else 3) * d * dff))


def flops_per_token(r: dict, T: int) -> tuple[int, int, int]:
    """(linear, unembedding, attention) FLOPs per token; attention dihitung penuh atas T key (seperti FlopCounterMode)."""
    return 2 * r["lin"], 2 * r["d"] * r["V"], 4 * r["L"] * T * r["H"] * r["hd"]


def cfg_json(repo: str, online: bool) -> dict:
    return json.loads(Path(hf_hub_download(repo, "config.json", local_files_only=not online)).read_text())


def id_(n) -> str:                                                       # 124439808 → 124.439.808
    return f"{n:,}".replace(",", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true", help="unduh config dan baca metadata safetensors lewat jaringan")
    ap.add_argument("--tanpa-flops", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    # ---- 1. GPT-2 small: tensor tersimpan vs parameter
    print("== GPT-2 small")
    path = hf_hub_download("openai-community/gpt2", "model.safetensors", local_files_only=not a.online)
    sd = load_file(path)                                                 # dict nama → tensor (mmap)
    total_el = sum(t.numel() for t in sd.values())
    buf = {k: t for k, t in sd.items() if k.endswith(".attn.bias")}     # titik di depan! "c_attn.bias" juga berakhiran "attn.bias"
    print(f"model.safetensors: {len(sd)} tensor, {id_(total_el)} elemen tersimpan")
    print(f"  buffer mask causal: {len(buf)} × {list(next(iter(buf.values())).shape)} = {id_(sum(t.numel() for t in buf.values()))}")
    print(f"  tanpa buffer: {id_(total_el - sum(t.numel() for t in buf.values()))}")
    del sd
    r = hitung(cfg_json("openai-community/gpt2", a.online))
    print(f"rumus 12d²+13d per blok: {id_(12 * r['d'] ** 2 + 13 * r['d'])}; total Vd + Td + 12·blok + 2d = {id_(r['total'])}")
    m = transformers.GPT2LMHeadModel(transformers.GPT2Config())          # bobot acak cukup untuk menghitung
    print(f"num_parameters() = {id_(m.num_parameters())} · exclude_embeddings=True → {id_(m.num_parameters(exclude_embeddings=True))}"
          f" · Kaplan 12·L·d² = {id_(12 * 12 * 768 ** 2)}")
    print("lm_head berbagi tensor dengan wte:", m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr(),
          f"· Σ state_dict = {id_(sum(t.numel() for t in m.state_dict().values()))} (bobot tied terhitung dua kali)")

    # ---- 2. preset gaya Llama: rumus vs angka resmi
    print("\n== Rumus vs angka resmi (API HF, 24 Des 2026)")
    print(f"{'repo':30s} {'rumus':>15s} {'resmi':>15s}  cocok  emb%  attn%  ffn%")
    for repo, resmi, cat in PRESET:
        r = hitung(cfg_json(repo, a.online))
        e = (r["emb"] + r["pos"] + r["unemb"]) / r["total"] * 100
        print(f"{repo:30s} {id_(r['total']):>15s} {id_(resmi):>15s}  {'✓' if r['total'] == resmi else '✗'}"
              f"  {e:4.1f}  {r['attn'] / r['total'] * 100:5.1f}  {r['ffn'] / r['total'] * 100:4.1f}")
    for repo in ("unsloth/Meta-Llama-3.1-8B", "mistralai/Mistral-7B-v0.3"):     # cek lokal: byte bf16 ÷ 2
        idx = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json", local_files_only=not a.online)).read_text())
        print(f"  {repo}: index total_size {id_(idx['metadata']['total_size'])} byte bf16 → {id_(idx['metadata']['total_size'] // 2)} parameter")
    p = hf_hub_download("HuggingFaceTB/SmolLM2-135M", "model.safetensors", local_files_only=not a.online)
    with safe_open(p, framework="pt") as f:                              # baca header saja, tanpa memuat data
        n_sm = sum(int(torch.Size(f.get_slice(k).get_shape()).numel()) for k in f.keys())
        print(f"  SmolLM2-135M model.safetensors: {len(list(f.keys()))} tensor, {id_(n_sm)} elemen (lm_head tidak disimpan karena tied)")

    # ---- 3. stories260K dari header .bin (aset kursus)
    from stories260k import _baca_aset
    raw, _ = _baca_aset()
    dim, hid, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    hs = dim // H
    blk = dim * dim + 2 * dim * (KV * hs) + dim * dim + 3 * dim * hid + 2 * dim
    print(f"\n== stories260K: header dim {dim}, hidden {hid}, L {L}, H {H}, KV {KV}, V {V}, T {T}")
    print(f"per lapis {id_(blk)} · total {id_(abs(V) * dim + L * blk + dim)} · float di berkas {id_((len(raw) - 28) // 4)}"
          f" (termasuk {id_(T * hs)} float tabel freq_cis lama)")

    # ---- 4. FLOPs: rumus vs FlopCounterMode
    if not a.tanpa_flops:
        from torch.utils.flop_counter import FlopCounterMode
        print("\n== FLOPs forward GPT-2 small (bobot acak, batch 1, attention eager)")
        cfg = transformers.GPT2Config()
        cfg._attn_implementation = "eager"
        model = transformers.GPT2LMHeadModel(cfg).eval()
        r = hitung(cfg_json("openai-community/gpt2", a.online))
        for T in (128, 1024):
            ids = torch.randint(0, cfg.vocab_size, (1, T))
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                model(ids)
            g = {str(k).split(".")[-1]: v for k, v in fc.get_flop_counts()["Global"].items()}
            lin, un, att = flops_per_token(r, T)
            print(f"T={T}: total {id_(fc.get_total_flops())} = addmm {id_(g.get('addmm', 0))} + mm {id_(g.get('mm', 0))} + bmm {id_(g.get('bmm', 0))}")
            print(f"       per token {id_(fc.get_total_flops() // T)} · rumus {id_(lin + un + att)} (linear {id_(lin)} + unembedding {id_(un)} + attention {id_(att)})")
    print(f"\nselesai {time.time() - t0:.1f} s (satu mesin, beban paralel)")


if __name__ == "__main__":
    main()
