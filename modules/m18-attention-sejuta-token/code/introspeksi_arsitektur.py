"""introspeksi_arsitektur.py — pola "model mini acak dari konfigurasi" untuk membedah mixer urutan model 2026 tanpa bobot.

Tingkat verifikasi (label campuran, research/R18 §15 butir 2):
  A. [dijalankan]   enam model MINI berbobot acak dibangun dari config kecil dan diberi satu forward (bukan training).
  B. [introspeksi]  config.json RESMI ditafsirkan transformers 5.27.1 (hanya objek config; tidak ada model dibuat).
  C. [dijalankan]   jumlah parameter satu layer ukuran ASLI dihitung di torch.device("meta") (tanpa memori bobot).
Tanpa jaringan: config resmi dibaca dari aset kursus assets/models/konfig-model.js (9 model) dan salinan lokal
code/config_resmi/ (7 model; sumber dan sha di code/config_resmi/SUMBER.md).
Jalankan dari folder modul (modules/m18-attention-sejuta-token/), ± 10–20 detik CPU, < 1 GB RAM:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\introspeksi_arsitektur.py
"""
from __future__ import annotations

import collections
import json
import re
import time
import warnings
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()          # sembunyikan peringatan fallback kernel linear attention
torch.manual_seed(0)
torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
print("transformers", transformers.__version__, "| torch", torch.__version__)

# ---------------------------------------------------------------------------------------------------------------
# A. Model mini acak dari config kecil  [dijalankan]
# ---------------------------------------------------------------------------------------------------------------
SMALL = dict(hidden_size=64, intermediate_size=128, vocab_size=256, max_position_embeddings=4096)
SPECS = {
    "gpt_oss": dict(num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_local_experts=4,
                    num_experts_per_tok=2, sliding_window=8, layer_types=["sliding_attention", "full_attention"] * 2),
    "gemma4_text": dict(num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                        num_global_key_value_heads=1, sliding_window=8, hidden_size_per_layer_input=0,
                        layer_types=["sliding_attention"] * 5 + ["full_attention"]),
    "qwen3_5_text": dict(num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                         layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2),
    "kimi_linear": dict(num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=None,
                        qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, moe_intermediate_size=32, num_experts=4,
                        num_experts_per_token=2, first_k_dense_replace=1, mla_use_nope=True,
                        pad_token_id=0, bos_token_id=1, eos_token_id=2,                 # default 163.839 > vocab 256
                        linear_attn_config={"kda_layers": [1, 2, 3, 5, 6, 7], "full_attn_layers": [4, 8],   # berbasis 1!
                                            "head_dim": 16, "num_heads": 4, "short_conv_kernel_size": 4}),
    "deepseek_v32": dict(num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=32,
                         qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, moe_intermediate_size=32, n_routed_experts=4,
                         num_experts_per_tok=2, n_group=1, topk_group=1, first_k_dense_replace=1,
                         index_n_heads=2, index_head_dim=16, index_topk=8),
    "deepseek_v4": dict(num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=1, head_dim=32, qk_rope_head_dim=8,
                        q_lora_rank=32, o_lora_rank=16, o_groups=2, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
                        index_n_heads=2, index_head_dim=16, index_topk=4, sliding_window=8, num_hash_layers=0,
                        compress_ratios=[0, 0, 4, 128, 4, 128, 0]),                    # 7 entri untuk 6 layer: terakhir = MTP
}


def mixer_of(layer):
    for name in ("linear_attn", "self_attn", "attention", "mixer"):
        m = getattr(layer, name, None)
        if m is not None:
            return type(m).__name__
    return "?"


def ringkas(xs):
    """['a','a','a','b'] → "3x a, 1x b" (urutan kemunculan)."""
    return ", ".join(f"{n}x {k}" for k, n in collections.Counter(xs).items())


print("\n== A. Model mini acak dari config kecil [dijalankan; satu forward, bukan training]")
for mt, kw in SPECS.items():
    t0 = time.time()
    cfg = AutoConfig.for_model(mt, **SMALL, **kw)
    model = AutoModelForCausalLM.from_config(cfg)                # bobot ACAK; tidak ada unduhan
    with torch.no_grad():
        logits = model(torch.randint(0, 256, (1, 24))).logits
    n = sum(p.numel() for p in model.parameters())
    print(f"[{mt}] {type(model).__name__}: {n:,} parameter, logits {tuple(logits.shape)}, {time.time() - t0:.2f} s")
    lt = getattr(cfg, "layer_types", None)
    if lt is not None:
        print("    layer_types:", lt)
    print("    mixer per layer:", [mixer_of(layer) for layer in model.model.layers])
    extra = {k: getattr(cfg, k) for k in ("compress_rates", "index_topk") if getattr(cfg, k, None) is not None}
    if extra:
        print("    field lain:", extra)

# ---------------------------------------------------------------------------------------------------------------
# B. Tafsiran transformers atas config.json resmi  [introspeksi]
# ---------------------------------------------------------------------------------------------------------------
src = (ROOT / "assets" / "models" / "konfig-model.js").read_text(encoding="utf-8")
aset = json.loads(re.search(r"V\.assets\['konfig-model'\] = (\{.*\});\s*\}\)\(\);\s*$", src, re.S).group(1))
ASET = {m["id"]: m for m in aset["paket_konfigurasi"]["model"]}
LOKAL = HERE / "config_resmi"
SKIP = ("model_type", "architectures", "auto_map", "transformers_version")
ITEMS = [  # (label, sumber, kunci, sub-config, model_type yang dipakai)
    ("gpt-oss-20b", "aset", "gpt-oss-20b", None, "gpt_oss"),
    ("Gemma 4 31B", "aset", "gemma-4-31b-it", "text_config", "gemma4_text"),
    ("Qwen3-Next-80B-A3B", "lokal", "Qwen__Qwen3-Next-80B-A3B-Instruct", None, "qwen3_next"),
    ("Qwen3.5-397B-A17B", "aset", "qwen3.5-397b-a17b", "text_config", "qwen3_5_moe_text"),
    ("Qwen4-35B-A3B", "aset", "qwen4-35b-a3b", "text_config", "qwen4_moe_text"),
    ("Kimi-Linear-48B-A3B", "lokal", "moonshotai__Kimi-Linear-48B-A3B-Instruct", None, "kimi_linear"),
    ("Kimi K3", "aset", "kimi-k3", "text_config", "kimi_linear"),
    ("DeepSeek-V3.2", "lokal", "deepseek-ai__DeepSeek-V3.2", None, "deepseek_v32"),
    ("DeepSeek-V4-Pro", "lokal", "deepseek-ai__DeepSeek-V4-Pro", None, "deepseek_v4"),
    ("DeepSeek-V4-Flash", "aset", "deepseek-v4-flash", None, "deepseek_v4"),
    ("MiniMax-M1-80k", "lokal", "MiniMaxAI__MiniMax-M1-80k", None, "minimax_m1"),
    ("MiniMax-M2", "lokal", "MiniMaxAI__MiniMax-M2", None, "minimax_m2"),
    ("MiniMax-M3", "aset", "minimax-m3", "text_config", "minimax_m3_vl_text"),
    ("Mistral-Large-4", "aset", "mistral-large-4", "text_config", "mistral_large4_text"),
    ("GLM-5.4", "aset", "glm-5.4", "text_config", "glm_loop_text"),
    ("Nemotron-Cascade-3", "lokal", "nvidia__Nemotron-Labs-Cascade-3-30B-A3B", None, "nemotron_h"),
]


def raw_config(sumber, kunci, sub):
    d = ASET[kunci]["config"] if sumber == "aset" else json.loads((LOKAL / f"{kunci}.config.json").read_text(encoding="utf-8"))
    return d[sub] if sub else d


def for_model_toleran(mt, d):
    """AutoConfig.for_model dengan perbaikan tipe. Kelas config 5.27.1 memvalidasi tipe secara ketat: field float yang
    berisi int (mis. routed_scaling_factor = 2) ditolak. Aset kursus dibuat lewat JSON JavaScript, yang menulis 2.0
    sebagai 2; config.json asli menulis 2.0. Bila ditolak karena itu, ubah field tersebut ke float lalu coba lagi."""
    d = dict(d)
    for _ in range(20):
        try:
            return AutoConfig.for_model(mt, **d)
        except Exception as e:
            msg = str(e)
            m = re.search(r"field '(\w+)'", msg)
            f = m.group(1) if m else None
            if f in d and "expected float, got int" in msg:
                d[f] = float(d[f])
                continue
            raise


print("\n== B. Tafsiran transformers 5.27.1 atas config.json resmi [introspeksi; tanpa membuat model]")
for label, sumber, kunci, sub, mt in ITEMS:
    d = {k: v for k, v in raw_config(sumber, kunci, sub).items() if k not in SKIP}
    try:
        cfg = for_model_toleran(mt, d)
    except Exception as e:                                       # mis. model_type belum terdaftar di versi ini
        print(f"{label:20s} [{mt}] GAGAL: {type(e).__name__}: {str(e)[:70]}")
        continue
    lt = getattr(cfg, "layer_types", None)
    if not lt:
        print(f"{label:20s} [{mt}] tanpa layer_types (semua layer sejenis)")
        continue
    extra = [f"{k}={getattr(cfg, k)}" for k in ("compress_rates", "index_topk", "index_block_size", "index_topk_blocks")
             if getattr(cfg, k, None) is not None]
    print(f"{label:20s} [{mt}] {len(lt)} layer: {ringkas(lt)}" + (f" | {'; '.join(extra)}" if extra else ""))

# ---------------------------------------------------------------------------------------------------------------
# C. Parameter satu layer ukuran asli, di perangkat "meta"  [dijalankan]
# ---------------------------------------------------------------------------------------------------------------
from transformers.models.deepseek_v32 import modeling_deepseek_v32 as d32  # noqa: E402
from transformers.models.kimi_linear import modeling_kimi_linear as kl  # noqa: E402
from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl as m3  # noqa: E402
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as q35  # noqa: E402


def cfg_resmi(label):
    _, sumber, kunci, sub, mt = next(it for it in ITEMS if it[0] == label)
    return for_model_toleran(mt, {k: v for k, v in raw_config(sumber, kunci, sub).items() if k not in SKIP})


def count(m):
    return sum(p.numel() for p in m.parameters())


print('\n== C. Parameter satu layer (ukuran asli) di torch.device("meta") [dijalankan; tanpa memori bobot]')
with torch.device("meta"):
    c = cfg_resmi("Qwen3.5-397B-A17B")
    print(f"Qwen3.5-397B  Gated DeltaNet (layer 0): {count(q35.Qwen3_5MoeGatedDeltaNet(c, 0)):,} | gated attention (layer 3): {count(q35.Qwen3_5MoeAttention(c, 3)):,}")
    c = cfg_resmi("Kimi-Linear-48B-A3B")
    print(f"Kimi-Linear   KDA (layer 0): {count(kl.KimiLinearDeltaAttention(c, 0)):,}")
    c = cfg_resmi("DeepSeek-V3.2")
    print(f"DeepSeek-V3.2 indexer DSA: {count(d32.DeepseekV32Indexer(c, 0)):,} | attention MLA + indexer: {count(d32.DeepseekV32Attention(c, 0)):,}")
    c = cfg_resmi("MiniMax-M3")
    print(f"MiniMax-M3    indexer MSA: {count(m3.MiniMaxM3VLIndexer(c, 5)):,} | attention (layer 5): {count(m3.MiniMaxM3VLAttention(c, 5)):,}")
st = 64 * 128 * 128
print(f"state Gated DeltaNet Qwen3.5-397B per layer per sekuens: 64 x 128 x 128 = {st:,} angka = {st * 4 / 2**20:.0f} MiB (fp32), berapa pun T")
