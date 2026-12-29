"""M11 · RoPE dua cara: bilangan kompleks dan sin/cos, dua konvensi pasangan, uji sifat.

Tingkat verifikasi: [dijalankan] — torch CPU, < 5 detik (di luar waktu impor transformers).
- rope_complex: konvensi berselang (2i, 2i+1) lewat torch.polar + torch.view_as_complex, seperti kode Llama asli Meta.
- versi sin/cos: diimpor dari project/llm_mini/rope.py (satu implementasi untuk modul dan proyek):
  style="pairs" (berselang, konvensi kursus) dan style="half" (rotate_half gaya transformers).
- Uji: kompleks = sin/cos, sifat relatif, norma tetap, kesetaraan dua konvensi lewat permutasi, dan paritas dengan
  LlamaRotaryEmbedding + apply_rotary_pos_emb dari transformers 5.27.1.
Jalankan dari folder modules/m11-posisi/:  python code/rope.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rope import _perm_pairs_to_half, apply_rope, build_rope_cache, rope_inv_freq  # noqa: E402

torch.set_num_threads(4)


def rope_complex(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """x: (T, d) float32/float64, pos: (T,). Pasangan (2i, 2i+1) dipandang sebagai bilangan kompleks lalu dikalikan e^{i·m·θ_i}."""
    T, d = x.shape
    real = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = 1.0 / base ** (torch.arange(0, d, 2, dtype=real) / d)       # (d/2,) θ_i
    ang = torch.outer(pos.to(real), inv_freq)                               # (T, d/2) sudut m·θ_i
    cis = torch.polar(torch.ones_like(ang), ang)                            # e^{i·m·θ_i}: complex64/complex128
    xc = torch.view_as_complex(x.to(real).reshape(T, d // 2, 2))            # view, bukan salinan
    return torch.view_as_real(xc * cis).flatten(-2)                         # (T, d)


def tabel(T: int, d: int, base: float = 10000.0, dtype=torch.float64):
    """cos/sin (T, d/2) dalam presisi yang diminta (float64 untuk menguji logika tanpa galat float32)."""
    inv = 1.0 / base ** (torch.arange(0, d, 2, dtype=dtype) / d)
    ang = torch.outer(torch.arange(T, dtype=dtype), inv)
    return ang.cos(), ang.sin()


def rot(x: torch.Tensor, m: int, base: float = 10000.0, style: str = "pairs") -> torch.Tensor:
    """Putar satu vektor (d,) ke posisi m (float64)."""
    d = x.shape[-1]
    c, s = tabel(m + 1, d, base)
    return apply_rope(x.view(1, 1, 1, d), c[m:m + 1], s[m:m + 1], style=style).view(d)


def main() -> None:
    rng = np.random.default_rng(11)
    x = torch.tensor(rng.standard_normal(64))
    # 1) kompleks = sin/cos (float64 dan float32)
    pos = torch.tensor([0, 1, 7, 100, 4095])
    c64, s64 = tabel(4096, 64)
    via_sincos = apply_rope(x.expand(5, 64).reshape(1, 1, 5, 64), c64, s64, positions=pos).view(5, 64)
    e64 = (rope_complex(x.expand(5, 64), pos) - via_sincos).abs().max().item()
    c32, s32 = build_rope_cache(4096, 64)
    e32 = (rope_complex(x.float().expand(5, 64), pos)
           - apply_rope(x.float().expand(5, 64).reshape(1, 1, 5, 64), c32, s32, positions=pos).view(5, 64)).abs().max().item()
    print(f"kompleks vs sin/cos: float64 {e64:.3e} | float32 {e32:.3e}")

    # 2) vektor uji d = 4 (R11 §2.5): θ = (1; 0,01)
    q, k = torch.tensor([1.0, 0.0, 0.5, -0.5], dtype=torch.float64), torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    print("θ d = 4:", rope_inv_freq(4).tolist())
    pairs = [(1, 0), (3, 2), (13, 12), (103, 102), (5, 2), (2, 5), (0, 0)]
    print("skor q_m·k_n d = 4:", " | ".join(f"({m},{n}) {float(rot(q, m) @ rot(k, n)):.6f}" for m, n in pairs))

    # 3) norma tetap: 50 vektor acak (d = 64), m = 1, 10, 1000, 100.000
    X = torch.tensor(np.random.default_rng(3).standard_normal((50, 64)))
    dn = max(abs(rot(v, m).norm().item() - v.norm().item()) for v in X for m in [1, 10, 1000, 100000])
    print(f"perubahan norma maks (50 vektor, m sampai 100.000): {dn:.3e}")

    # 4) dua konvensi: berselang vs separuh, dengan dan tanpa permutasi P
    qa, ka = torch.tensor(rng.standard_normal(64)), torch.tensor(rng.standard_normal(64))
    P = _perm_pairs_to_half(64)
    s_int = float(rot(qa, 37) @ rot(ka, 5))
    s_half_perm = float(rot(qa[P], 37, style="half") @ rot(ka[P], 5, style="half"))
    s_half_raw = float(rot(qa, 37, style="half") @ rot(ka, 5, style="half"))
    e_perm = (rot(qa[P], 37, style="half") - rot(qa, 37)[P]).abs().max().item()
    print(f"skor (37, 5): berselang {s_int:.6f} | separuh + permutasi {s_half_perm:.6f} | separuh TANPA permutasi {s_half_raw:.6f}")
    print(f"RoPE_half(P x) - P RoPE_berselang(x), galat maks: {e_perm:.3e}")

    # 5) paritas dengan transformers 5.27.1 (konvensi separuh, float32)
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

    cfg = LlamaConfig(hidden_size=512, num_attention_heads=8, head_dim=64, max_position_embeddings=4096)
    torch.manual_seed(0)
    qh, kh = torch.randn(1, 8, 5, 64), torch.randn(1, 8, 5, 64)
    position_ids = torch.tensor([[0, 1, 7, 100, 4095]])
    cos_hf, sin_hf = LlamaRotaryEmbedding(cfg)(qh, position_ids)
    q_hf, k_hf = apply_rotary_pos_emb(qh, kh, cos_hf, sin_hf)
    q_my = apply_rope(qh, c32, s32, positions=position_ids, style="half")
    k_my = apply_rope(kh, c32, s32, positions=position_ids, style="half")
    print("transformers: cos", tuple(cos_hf.shape), "| galat maks q", f"{(q_hf - q_my).abs().max().item():.3e}",
          "| k", f"{(k_hf - k_my).abs().max().item():.3e}")

    # 6) jebakan dtype yang nyata
    try:
        torch.view_as_complex(torch.randn(4, 2, dtype=torch.bfloat16))
    except Exception as e:  # noqa: BLE001
        print("view_as_complex(bfloat16):", type(e).__name__ + ":", str(e).splitlines()[0])
    try:
        torch.polar(torch.ones(2), torch.zeros(2, dtype=torch.float64))
    except Exception as e:  # noqa: BLE001
        print("polar(float32, float64):", type(e).__name__ + ":", str(e).splitlines()[0])


if __name__ == "__main__":
    main()
