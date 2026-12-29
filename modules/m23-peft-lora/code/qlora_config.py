r"""Resep QLoRA modern dengan semua jebakan default ditulis eksplisit.

Modul M23 · rancangan: research/R23-peft-lora.md §2.5, §4.4, §7.3.
Tingkat verifikasi: [tidak dijalankan: butuh GPU CUDA dan bitsandbytes; bitsandbytes tidak terpasang di venv kursus]
untuk bagian training. Signature BitsAndBytesConfig, prepare_model_for_kbit_training, LoraConfig, dan get_peft_model
dicek dengan introspeksi (transformers 5.27.1, peft 0.22.0). Bila CUDA atau bitsandbytes tidak ada (seperti di mesin
pembuat kursus), skrip mencetak konfigurasi dan estimasi memori (rumus lab-memori-peft) lalu keluar dengan kode 0.

Pemakaian:  python qlora_config.py [--model Qwen/Qwen3-8B] [--r 64]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

import torch
from transformers import BitsAndBytesConfig

GiB = 2 ** 30
# Dimensi dari config.json resmi Qwen3-8B (R23 §7.3): d, FFN, L, head Q × head_dim, KV head, total parameter.
QWEN3_8B = dict(d=4096, ff=12288, L=36, H=32, hd=128, KV=8, total=8_190_735_360)


def estimasi(c: dict, r: int, dq: bool = True, b_adapter: int = 4) -> dict:
    """Memori tanpa aktivasi (byte): full 16 B/param; LoRA = base bf16 + adapter (bobot, gradien, m, v);
    QLoRA = linear blok 4 bit + konstanta kuantisasi (0,127 bit dengan double quant, 0,5 tanpa) + sisanya bf16."""
    d, ff, L, H, hd, KV = c["d"], c["ff"], c["L"], c["H"], c["hd"], c["KV"]
    shapes = [(H * hd, d), (KV * hd, d), (KV * hd, d), (d, H * hd), (ff, d), (ff, d), (d, ff)]   # (out, in)
    n_lin = L * sum(o * i for o, i in shapes)
    n_lora = L * r * sum(o + i for o, i in shapes)
    N = c["total"]
    adapter = n_lora * (b_adapter + b_adapter + 8)              # bobot + gradien + Adam m, v (fp32: 4 + 4 + 8)
    qc = 0.127 if dq else 0.5
    return dict(n_lora=n_lora, full=16 * N, lora=2 * N + adapter, qlora=n_lin * (4 + qc) / 8 + 2 * (N - n_lin) + adapter)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--r", type=int, default=64)
    a = ap.parse_args()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",              # default 'fp4' → wajib ditulis
        bnb_4bit_use_double_quant=True,         # default False
        bnb_4bit_compute_dtype=torch.bfloat16,  # default None (= float32, lambat)
    )
    print("BitsAndBytesConfig:", {k: str(v) for k, v in bnb.to_dict().items()
                                  if k in ("load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant", "bnb_4bit_compute_dtype")})
    e = estimasi(QWEN3_8B, a.r)
    print(f"Estimasi {a.model} (tanpa aktivasi), LoRA r={a.r} semua linear: terlatih {e['n_lora']:,} parameter")
    for k in ("full", "lora", "qlora"):
        print(f"  {k:5s} {e[k] / GiB:8.2f} GiB")
    ada_cuda = torch.cuda.is_available()
    ada_bnb = importlib.util.find_spec("bitsandbytes") is not None
    if not (ada_cuda and ada_bnb):
        print(f"lewati training: CUDA={ada_cuda}, bitsandbytes={ada_bnb} (QLoRA butuh GPU CUDA + bitsandbytes)")
        return 0

    # ------- bagian di bawah ini TIDAK dijalankan di mesin pembuat kursus (tanpa GPU) -------
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            activation_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.r, lora_alpha=16, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)       # dipanggil SESUDAH prepare_model_for_kbit_training
    model.print_trainable_parameters()
    # lanjutkan dengan trl.SFTTrainer (M22) atau loop sendiri; LR awal 2e-4 (resep QLoRA untuk 7B/13B), lalu sapu.
    return 0


if __name__ == "__main__":
    sys.exit(main())
