"""introspeksi_alternatif.py — kelas arsitektur alternatif di transformers 5.27.1 dan ukuran cache model mini acak (M21).

Label campuran:
  [introspeksi] bagian 1: daftar model_type alternatif di CONFIG_MAPPING_NAMES (tidak ada model yang dijalankan);
  [dijalankan]  bagian 2–3: model mini BOBOT ACAK dibuat dari konfigurasi, satu forward use_cache=True, lalu jumlah
                elemen tensor di objek cache dihitung. Tidak ada training dan tidak ada unduhan.

torch 2.16.0+cpu, transformers 5.27.1. Satu proses < 1 GB RAM, ± 10–30 detik.
Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\introspeksi_alternatif.py
"""
from __future__ import annotations

import re
import time
import warnings

import torch
import transformers
from transformers import (JambaConfig, JambaForCausalLM, LlamaConfig, LlamaForCausalLM, Mamba2Config,
                          Mamba2ForCausalLM, MambaConfig, MambaForCausalLM, RwkvConfig, RwkvForCausalLM,
                          xLSTMConfig, xLSTMForCausalLM)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
V = 128                                                   # vocabulary mainan


def daftar_alternatif():
    """[introspeksi] model_type yang namanya cocok dengan keluarga alternatif."""
    pat = re.compile(r"mamba|jamba|zamba|bamba|rwkv|xlstm|recurrent|falcon_h|nemotron_h|granitemoehybrid|lfm|"
                     r"qwen3_next|kimi_linear|blt|diffusion|loop", re.I)
    ada = [k for k in sorted(CONFIG_MAPPING_NAMES) if pat.search(k)]
    tidak = [k for k in ("llada", "dream", "glm_loop", "rwkv7", "ouro", "huginn_raven", "nemotron_labs_diffusion")
             if k not in CONFIG_MAPPING_NAMES]
    return len(CONFIG_MAPPING_NAMES), ada, tidak


def buat_mini(nama: str):
    """Model mini bobot acak (seed 0). Konfigurasi sama dengan tabel R21 §3.2."""
    torch.manual_seed(0)
    if nama == "llama":
        cfg = LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=172, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2)
        return LlamaForCausalLM(cfg)
    if nama == "mamba":
        return MambaForCausalLM(MambaConfig(vocab_size=V, hidden_size=64, state_size=16, num_hidden_layers=2,
                                            expand=2, conv_kernel=4))
    if nama == "mamba2":
        return Mamba2ForCausalLM(Mamba2Config(vocab_size=V, hidden_size=64, state_size=16, num_heads=8, head_dim=16,
                                              num_hidden_layers=2, expand=2, n_groups=1, chunk_size=16))
    if nama == "rwkv":
        return RwkvForCausalLM(RwkvConfig(vocab_size=V, hidden_size=64, num_hidden_layers=2,
                                          intermediate_size=128, context_length=128))
    if nama == "xlstm":   # qk_dim_factor=0.5 (bawaan) gagal dengan cache pada ukuran mini; 1.0 berjalan
        return xLSTMForCausalLM(xLSTMConfig(vocab_size=V, hidden_size=64, embedding_dim=64, num_heads=4,
                                            num_blocks=2, num_hidden_layers=2, qk_dim_factor=1.0, v_dim_factor=1.0))
    if nama == "jamba":   # 4 layer: attention di layer 2 (offset 2, periode 4), sisanya Mamba; MoE 4 expert tiap 2 layer
        return JambaForCausalLM(JambaConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                            num_attention_heads=4, num_key_value_heads=2, attn_layer_period=4,
                                            attn_layer_offset=2, expert_layer_period=2, expert_layer_offset=1,
                                            num_experts=4, num_experts_per_tok=2, mamba_d_state=16))
    raise ValueError(nama)


def n_elem(obj, d: int = 0) -> int:
    """Jumlah elemen semua tensor di objek cache (ditelusuri rekursif)."""
    if torch.is_tensor(obj):
        return obj.numel()
    if d > 5:
        return 0
    if isinstance(obj, (list, tuple)):
        return sum(n_elem(x, d + 1) for x in obj)
    if isinstance(obj, dict):
        return sum(n_elem(x, d + 1) for x in obj.values())
    if hasattr(obj, "__dict__"):
        return sum(n_elem(x, d + 1) for x in vars(obj).values())
    return 0


def ukuran_cache(model, T: int) -> int:
    """[dijalankan] satu forward use_cache=True pada T token acak; kembalikan jumlah elemen cache."""
    model.eval()
    with torch.no_grad():
        out = model(torch.randint(0, V, (1, T)), use_cache=True)
    # Llama/Jamba: past_key_values; Mamba/Mamba2/xLSTM: cache_params; RWKV (v4): state (5 tensor per layer)
    cache = getattr(out, "past_key_values", None) or getattr(out, "cache_params", None) or getattr(out, "state", None)
    return n_elem(cache)


def rincian_mamba(model):
    """Parameter per submodul layer pertama Mamba mini (cocokkan dengan hitungan tangan)."""
    lay = model.backbone.layers[0]
    return {n: p.numel() for n, p in lay.named_parameters()}


def main():
    t0 = time.time()
    print("transformers", transformers.__version__, "| torch", torch.__version__)
    total, ada, tidak = daftar_alternatif()
    print(f"\n[introspeksi] CONFIG_MAPPING_NAMES: {total} tipe. Keluarga alternatif yang ada:\n  {ada}")
    print(f"  tidak ada (perlu trust_remote_code atau versi lebih baru): {tidak}")
    print("\n[dijalankan] model mini bobot acak: parameter dan elemen cache sesudah satu forward")
    print(f"  {'model':8s} {'parameter':>10s} {'cache T=16':>11s} {'cache T=64':>11s}")
    for nama in ("llama", "mamba", "mamba2", "rwkv", "xlstm", "jamba"):
        m = buat_mini(nama)
        npar = sum(p.numel() for p in m.parameters())
        c16, c64 = ukuran_cache(m, 16), ukuran_cache(m, 64)
        print(f"  {nama:8s} {npar:>10d} {c16:>11d} {c64:>11d}   {'tumbuh' if c64 > c16 else 'tetap'}")
        if nama == "mamba":
            rinci = rincian_mamba(m)
    print("\n[dijalankan] parameter layer 0 Mamba mini:", rinci, "| jumlah", sum(rinci.values()))
    # jebakan terukur: xLSTM mini dengan qk_dim_factor bawaan (0.5) gagal saat forward dengan cache
    torch.manual_seed(0)
    m = xLSTMForCausalLM(xLSTMConfig(vocab_size=V, hidden_size=64, embedding_dim=64, num_heads=4, num_blocks=2,
                                     num_hidden_layers=2))
    try:
        ukuran_cache(m, 16)
        print("\n[dijalankan] xLSTM qk_dim_factor=0.5: berjalan")
    except Exception as e:                                  # noqa: BLE001
        print(f"\n[dijalankan] xLSTM qk_dim_factor=0.5 (bawaan): {type(e).__name__}: {str(e)[:70]}")
    print(f"\nwaktu sesudah impor: {time.time() - t0:.1f} detik")


if __name__ == "__main__":
    main()
