r"""Uji fungsional: berapa banyak efek fine-tuning yang tersisa bila ΔW dipotong ke rank r?

Modul M23 · rancangan: research/R23-peft-lora.md §2.2 (uji fungsional) dan §4.3.
Tingkat verifikasi: [dijalankan] — inferensi CPU saja (tanpa training), ±1–2 menit, puncak memori ±1,3 GB.

Cara kerja:
  1. Muat SmolLM2-135M-Instruct (float32). Untuk 6 prompt chat, simpan jawaban greedy 40 token sebagai acuan.
  2. Untuk 210 matriks proyeksi (q, k, v, o, gate, up, down × 30 lapis): ΔW = W_instruct − W_base, lalu SVD.
  3. Ganti setiap W dengan W_base + ΔW_r (aproksimasi rank-r terbaik); embedding dan norm tetap instruct.
  4. Ukur KL(instruct ‖ varian) per token jawaban, persen posisi dengan argmax sama, dan NLL jawaban instruct.
  "base murni" = seluruh bobot base (termasuk embedding dan norm), sebagai batas atas celah.
Ini aproksimasi pasca-hoc dari update full fine-tuning, bukan LoRA yang dilatih dari awal.

Pemakaian (dari folder modules/m23-peft-lora/code/):  python delta_fungsional.py [--out out/fungsional.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
torch.manual_seed(0)
IREPO, IREV = "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BREPO, BREV = "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
PROMPTS = ["What is the capital of France?", "Write a haiku about the ocean.", "Give me three tips to sleep better.",
           "Explain what a neural network is in one sentence.", "How do I make a cup of tea?", "What is 12 times 7?"]
RANKS = [0, 1, 4, 16, 64, 128, 256, "full"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out/fungsional.json")
    a = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(IREPO, revision=IREV, local_files_only=True)
    inst = AutoModelForCausalLM.from_pretrained(IREPO, revision=IREV, dtype=torch.float32, local_files_only=True).eval()
    seqs = []
    with torch.no_grad():
        for p in PROMPTS:
            enc = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
            ids = enc["input_ids"] if hasattr(enc, "keys") else enc          # transformers v5: BatchEncoding
            out = inst.generate(ids, max_new_tokens=40, do_sample=False)
            seqs.append((out, ids.shape[1]))
    print("contoh jawaban instruct:", repr(tok.decode(seqs[0][0][0, seqs[0][1]:], skip_special_tokens=True))[:90])

    def logprobs(model):
        with torch.no_grad():
            return [torch.log_softmax(model(out).logits[0, L - 1:-1], -1) for out, L in seqs]   # posisi yang memprediksi jawaban

    ref = logprobs(inst)
    params = dict(inst.named_parameters())
    names = [n for n in params if n.endswith("proj.weight")]                 # 210 matriks proyeksi
    W_inst = {n: params[n].detach().to(torch.bfloat16) for n in names}        # bobot asli bf16: disimpan tanpa rugi
    bp = hf_hub_download(BREPO, "model.safetensors", revision=BREV, local_files_only=True)
    fac, W_base = {}, {}
    with safe_open(bp, "pt") as f:
        for n in names:
            Wb = f.get_tensor(n)                                                # bf16
            D = W_inst[n].float() - Wb.float()
            U, S, Vh = torch.linalg.svd(D, full_matrices=False)
            fac[n] = (U[:, :256].contiguous(), S[:256].contiguous(), Vh[:256].contiguous())
            W_base[n] = Wb
        lain_base = {n: f.get_tensor(n).float() for n in params if n not in names}
    print(f"SVD {len(names)} matriks selesai, {time.time() - t0:.1f} detik")

    def set_rank(r):
        with torch.no_grad():
            for n in names:
                if r == "full":
                    params[n].copy_(W_inst[n].float())
                elif r == 0:
                    params[n].copy_(W_base[n].float())
                else:
                    U, S, Vh = fac[n]
                    params[n].copy_(W_base[n].float() + (U[:, :r] * S[:r]) @ Vh[:r])

    def score(lp):
        n = sum(r.shape[0] for r in ref)
        kl = sum((r.exp() * (r - q)).sum().item() for r, q in zip(ref, lp)) / n
        top1 = sum((r.argmax(-1) == q.argmax(-1)).sum().item() for r, q in zip(ref, lp)) / n
        nll = -sum(q.gather(-1, out[0, L:].unsqueeze(-1)).sum().item() for q, (out, L) in zip(lp, seqs)) / n
        return kl, top1, nll

    hasil = []
    print("rank   KL(instruct‖varian) nat/token   top-1 sama   NLL jawaban instruct")
    for r in RANKS:
        set_rank(r)
        kl, t1, nll = score(logprobs(inst))
        hasil.append(dict(rank=r, kl=round(kl, 4), top1_sama=round(t1, 4), nll=round(nll, 4)))
        print(f"{str(r):6s} {kl:10.4f} {100 * t1:22.1f}% {nll:14.4f}")
    with torch.no_grad():                                                     # base murni: semua bobot base
        set_rank(0)
        for n, v in lain_base.items():
            params[n].copy_(v)
        kl, t1, nll = score(logprobs(inst))
    hasil.append(dict(rank="base_murni", kl=round(kl, 4), top1_sama=round(t1, 4), nll=round(nll, 4)))
    print(f"base murni {kl:6.4f} {100 * t1:22.1f}% {nll:14.4f}")
    k0 = hasil[0]["kl"]
    for h in hasil:
        if h["rank"] in (16, 64):
            print(f"rank {h['rank']} menutup {100 * (k0 - h['kl']) / k0:.1f}% celah KL rank 0")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(_sumber=f"{IREPO} rev {IREV} vs varian W_base ({BREPO} rev {BREV}) + rank-r(ΔW) pada 210 matriks proyeksi; "
                       "embedding dan norm tetap instruct; 6 prompt chat bahasa Inggris, jawaban greedy instruct 40 token; "
                       "modules/m23-peft-lora/code/delta_fungsional.py", _versi=dict(torch=torch.__version__), hasil=hasil), f)
    print(f"tulis {a.out} · total {time.time() - t0:.1f} detik")
    return 0


if __name__ == "__main__":
    sys.exit(main())
