"""moe_mini_introspeksi.py — model MoE mini BERBOBOT ACAK dari config: nama kelas router/expert, shape bobot, router_logits, aux_loss.

Tingkat verifikasi: [introspeksi] — model dibangun dari config (tanpa unduhan bobot, tanpa training) dan satu forward kecil
dijalankan hanya untuk membaca bentuk keluaran. ±10 detik termasuk impor transformers.
Jalankan dari folder modul (modules/m19-mixture-of-experts/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\moe_mini_introspeksi.py

Yang ditunjukkan (research/R19-mixture-of-experts.md §4.3):
  - nama kelas blok MoE, router, dan expert per keluarga (Mixtral, Qwen3-MoE, DeepSeek-V3, gpt-oss);
  - expert disimpan sebagai tensor gabungan: gate_up_proj (E, 2f, d) dan down_proj (E, d, f);
  - aux_loss transformers bernilai ±k (bukan 1) saat routing hampir seimbang, karena f dibagi T saja (Σf = k);
  - DeepSeek-V3 tidak menghitung aux_loss (penyeimbangnya bias e_score_correction_bias).
"""
from __future__ import annotations

import inspect
import sys
import time

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.mixtral import modeling_mixtral

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(4)
print("torch", torch.__version__, "· transformers", transformers.__version__)

BASE = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64)
KELUARGA = {
    "mixtral": dict(num_local_experts=4, num_experts_per_tok=2),
    "qwen3_moe": dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=16, head_dim=8),
    "deepseek_v3": dict(num_key_value_heads=4, n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=16,
                        first_k_dense_replace=1, n_group=2, topk_group=1, kv_lora_rank=8, q_lora_rank=16, qk_nope_head_dim=8,
                        qk_rope_head_dim=4, v_head_dim=8),
    "gpt_oss": dict(head_dim=8, num_local_experts=4, num_experts_per_tok=2, layer_types=["sliding_attention", "full_attention"], sliding_window=8),
}

for mt, kw in KELUARGA.items():
    torch.manual_seed(0)                                           # seed sebelum membuat model
    cfg = AutoConfig.for_model(mt, **{**BASE, **kw})
    t0 = time.time()
    model = AutoModelForCausalLM.from_config(cfg).eval()           # bobot acak: hanya untuk membaca struktur
    ids = torch.randint(0, cfg.vocab_size, (1, 7))
    with torch.no_grad():
        out = model(ids, output_router_logits=True)               # tanpa flag ini aux_loss tidak dihitung
    blk = model.model.layers[-1].mlp                               # layer terakhir pasti MoE (DeepSeek-V3: layer 0 dense)
    router = getattr(blk, "gate", None) or getattr(blk, "router", None)
    rl = out.router_logits if isinstance(out.router_logits, (tuple, list)) else ()
    aux = getattr(out, "aux_loss", None)
    print(f"\n## {mt}: {type(model).__name__}, {sum(p.numel() for p in model.parameters()):,} parameter acak, {time.time() - t0:.2f} s")
    print(f"   blok MoE : {type(blk).__name__}")
    print(f"   router   : {type(router).__name__}  parameter {[(n, tuple(p.shape)) for n, p in router.named_parameters()]}"
          f"  buffer {[(n, tuple(b.shape)) for n, b in router.named_buffers()]}")
    print(f"   expert   : {type(blk.experts).__name__}  {[(n, tuple(p.shape)) for n, p in blk.experts.named_parameters()]}")
    print(f"   router_logits: {[tuple(x.shape) for x in rl]}   aux_loss: {None if aux is None else round(float(aux), 4)}")

print("\nsignature:")
print("   MixtralTopKRouter.forward", inspect.signature(modeling_mixtral.MixtralTopKRouter.forward))
print("   load_balancing_loss_func", inspect.signature(modeling_mixtral.load_balancing_loss_func))
print("\nsumber MixtralTopKRouter.forward (transformers terpasang):")
print(inspect.getsource(modeling_mixtral.MixtralTopKRouter.forward))
