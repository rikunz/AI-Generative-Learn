r"""LoRA dengan peft pada model publik kecil: pasang, hitung parameter terlatih, buktikan B = 0, latih 3 langkah, merge.

Modul M23 · rancangan: research/R23-peft-lora.md §4.1, §4.5, §11.
Tingkat verifikasi: [introspeksi] (signature API dicetak dari versi terpasang) + [smoke] (3 langkah AdamW pada SATU
kalimat, ±10 detik CPU; ini uji bahwa kode berjalan, bukan training). Versi: peft 0.22.0, transformers 5.27.1, torch 2.16.0.

Pemakaian (dari folder modules/m23-peft-lora/code/):
  python lora_peft.py                                  # SmolLM2-135M dari cache, r 8, 7 proyeksi
  python lora_peft.py --r 16 --targets q_proj v_proj   # konfigurasi lain
  python lora_peft.py --offline-mini                   # tanpa unduhan: LlamaConfig mini berbobot acak
"""
from __future__ import annotations

import argparse
import copy
import inspect
import os
import shutil
import sys
import tempfile
import time

import torch
import peft
import transformers
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

torch.set_num_threads(4)
MID, REV = "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
ALL7 = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def introspeksi():
    print(f"[introspeksi] torch {torch.__version__} · transformers {transformers.__version__} · peft {peft.__version__}")
    print("  get_peft_model", inspect.signature(get_peft_model))
    print("  PeftModel.from_pretrained", inspect.signature(PeftModel.from_pretrained))
    from peft.tuners.lora import LoraModel
    print("  LoraModel.merge_and_unload", inspect.signature(LoraModel.merge_and_unload))
    print("  hasattr(PeftModel, 'merge_and_unload') =", hasattr(PeftModel, "merge_and_unload"))
    c = LoraConfig()
    print(f"  LoraConfig() default: r={c.r} lora_alpha={c.lora_alpha} lora_dropout={c.lora_dropout} "
          f"bias={c.bias!r} init_lora_weights={c.init_lora_weights} use_rslora={c.use_rslora}")


def muat(a):
    if a.offline_mini:                                   # model mini acak: bentuk gaya Llama, tanpa unduhan
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=172, num_hidden_layers=2,
                          num_attention_heads=8, num_key_value_heads=4)
        return None, AutoModelForCausalLM.from_config(cfg).eval()
    tok = AutoTokenizer.from_pretrained(MID, revision=REV, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(MID, revision=REV, dtype=torch.float32, local_files_only=True).eval()
    return tok, base


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--targets", nargs="+", default=ALL7)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--offline-mini", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    introspeksi()
    torch.manual_seed(0)                                 # seed SEBELUM memasang adapter (A diacak saat dipasang)
    tok, base = muat(a)
    n_base = sum(p.numel() for p in base.parameters())
    print(f"model {'mini acak' if a.offline_mini else MID}: {n_base:,} parameter · muat {time.time() - t0:.1f} s")
    if tok is not None:
        enc = tok("Budi pergi ke pasar membeli sayur dan buah untuk ibunya.", return_tensors="pt")
    else:
        enc = {"input_ids": torch.randint(0, 512, (1, 12), generator=torch.Generator().manual_seed(0))}
    with torch.no_grad():
        ref = base(**enc).logits

    # 1) Hitung parameter terlatih untuk beberapa konfigurasi (pada salinan base; get_peft_model mengubah model in-place)
    for name, tm, r in [("q,v r8", ["q_proj", "v_proj"], 8), ("7 proyeksi r8", ALL7, 8), ("7 proyeksi r16", ALL7, 16),
                        ("7 proyeksi r64", ALL7, 64), ('"all-linear" r8', "all-linear", 8)]:
        pm = get_peft_model(copy.deepcopy(base), LoraConfig(r=r, lora_alpha=2 * r, target_modules=tm, task_type=TaskType.CAUSAL_LM))
        tr, tot = pm.get_nb_trainable_parameters()
        print(f"  {name:16s} terlatih={tr:>10,}  total={tot:>12,}  {100 * tr / tot:.4f}% (penyebut peft)  "
              f"{100 * tr / n_base:.4f}% dari base")
        del pm

    # 2) Pasang konfigurasi utama dan cek bahwa keluaran awal identik (B = 0)
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=a.targets, task_type=TaskType.CAUSAL_LM)
    pm = get_peft_model(base, cfg)                       # in-place pada `base`
    pm.print_trainable_parameters()
    q = pm.base_model.model.model.layers[0].self_attn.q_proj
    print(f"  {type(q).__name__}: lora_A {tuple(q.lora_A['default'].weight.shape)} lora_B {tuple(q.lora_B['default'].weight.shape)} "
          f"scaling {q.scaling}  |B|max awal {q.lora_B['default'].weight.abs().max().item()}")
    pm.eval()
    with torch.no_grad():
        print("  init max|Δlogit| vs base:", (pm(**enc).logits - ref).abs().max().item())

    # 3) Smoke: beberapa langkah AdamW pada satu kalimat; hanya parameter lora_ yang boleh punya gradien
    layer3 = pm.base_model.model.model.layers[min(1, len(pm.base_model.model.model.layers) - 1)].mlp.down_proj
    w_before = layer3.base_layer.weight.detach().clone()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3)
    pm.train(); losses = []
    for step in range(a.steps):
        out = pm(**enc, labels=enc["input_ids"])
        opt.zero_grad(); out.loss.backward()
        if step == 0:
            ng = sum(1 for _, p in pm.named_parameters() if p.grad is not None)
            nl = [n for n, p in pm.named_parameters() if p.grad is not None and "lora_" not in n]
            print(f"  parameter bergradien: {ng} · non-LoRA bergradien: {len(nl)}")
        opt.step(); losses.append(round(out.loss.item(), 4))
    print(f"  {a.steps} langkah loss: {losses} · bobot base tidak berubah: {torch.equal(w_before, layer3.base_layer.weight)}")

    # 4) Simpan adapter, merge (TIDAK in-place: tampung hasilnya), muat ulang
    pm.eval()
    with torch.no_grad():
        la = pm(**enc).logits
    tmp = tempfile.mkdtemp(prefix="m23_adapter_")
    pm.save_pretrained(tmp)
    print("  berkas adapter:", {f: os.path.getsize(os.path.join(tmp, f)) for f in sorted(os.listdir(tmp))})
    merged = pm.merge_and_unload()
    print(f"  merge_and_unload → {type(merged).__name__}, masih ada lora_: {any('lora_' in n for n, _ in merged.named_parameters())}")
    with torch.no_grad():
        print("  max|Δlogit| merge vs adapter:", (merged(**enc).logits - la).abs().max().item())
    if tok is not None:
        base2 = AutoModelForCausalLM.from_pretrained(MID, revision=REV, dtype=torch.float32, local_files_only=True).eval()
        re = PeftModel.from_pretrained(base2, tmp)       # default is_trainable=False → adapter beku
        print("  muat ulang: ada parameter requires_grad?", any(p.requires_grad for p in re.parameters()))
        with torch.no_grad():
            print("  max|Δlogit| muat ulang vs adapter:", (re(**enc).logits - la).abs().max().item())
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"total {time.time() - t0:.1f} detik")
    return 0


if __name__ == "__main__":
    sys.exit(main())
