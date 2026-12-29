"""M11 · Uji project/llm_mini/rope.py terhadap transformers 5.27.1.

Tingkat verifikasi: [dijalankan] — fungsi murni, CPU, ±5 detik termasuk impor transformers. Tidak ada training.
Yang diuji: frekuensi linear/dynamic/yarn/llama3 vs ROPE_INIT_FUNCTIONS (fungsi privat transformers, hanya pembanding),
faktor suhu YaRN, partial rotary, posisi KV cache (offset), sifat relatif di float32, dan modul RotaryEmbedding.
Jalankan dari folder modules/m11-posisi/:  python code/uji_rope_proyek.py   (keluar dengan kode 1 bila ada yang gagal)
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rope import RotaryEmbedding, _attention_factor, apply_rope, build_rope_cache, rope_inv_freq  # noqa: E402

torch.set_num_threads(4)
GAGAL = []


def cek(nama: str, galat: float, tol: float) -> None:
    ok = galat <= tol
    if not ok:
        GAGAL.append(nama)
    print(f"[{'lolos' if ok else 'GAGAL'}] {nama}: galat {galat:.3e} (toleransi {tol:g})")


def main() -> None:
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    torch.manual_seed(0)

    def hf(typ, head_dim, max_pos, rp, seq_len=None):
        cfg = LlamaConfig(hidden_size=head_dim * 8, num_attention_heads=8, head_dim=head_dim,
                          max_position_embeddings=max_pos, rope_parameters=dict(rp, rope_type=typ))
        return ROPE_INIT_FUNCTIONS[typ](cfg, None, seq_len=seq_len) if seq_len else ROPE_INIT_FUNCTIONS[typ](cfg)

    # 1) linear (position interpolation): θ/s
    sc = {"rope_type": "linear", "factor": 4.0}
    inv_hf, _ = hf("linear", 128, 8192, {"rope_theta": 10000.0, "factor": 4.0})
    cek("linear factor 4, head 128", (rope_inv_freq(128, 1e4, scaling=sc) - inv_hf).abs().max().item(), 0)

    # 2) dynamic NTK pada seq_len = 2 × L
    sc = {"rope_type": "dynamic", "factor": 2.0, "original_max_position_embeddings": 4096, "seq_len": 8192}
    inv_hf, _ = hf("dynamic", 128, 4096, {"rope_theta": 10000.0, "factor": 2.0}, seq_len=8192)
    inv_my = rope_inv_freq(128, 1e4, scaling=sc)
    cek("dynamic factor 2, seq_len 8192", (inv_my - inv_hf).abs().max().item(), 1e-12)
    print("    base efektif dynamic:", round(10000 * (2 * 8192 / 4096 - 1) ** (128 / 126), 1))

    # 3) YaRN konfigurasi gpt-oss (head 64, θ 150.000, s 32, L 4096, β 32/1, truncate False)
    rp = {"rope_theta": 150000.0, "factor": 32.0, "original_max_position_embeddings": 4096,
          "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False}
    inv_hf, af_hf = hf("yarn", 64, 131072, rp)
    sc = dict(rp, rope_type="yarn")
    inv_my = rope_inv_freq(64, 150000.0, scaling=sc)
    cek("yarn gpt-oss θ'", (inv_my - inv_hf).abs().max().item(), 0)
    cek("yarn gpt-oss attention_factor", abs(_attention_factor(sc) - af_hf), 0)
    print("    attention_factor:", af_hf, "| θ' 4 pertama:", [round(v, 7) for v in inv_my[:4].tolist()])

    # 4) YaRN gaya DeepSeek-V3 (θ 10⁴, s 40, mscale = mscale_all_dim = 1, truncate bawaan True)
    rp = {"rope_theta": 10000.0, "factor": 40.0, "original_max_position_embeddings": 4096,
          "beta_fast": 32, "beta_slow": 1, "mscale": 1.0, "mscale_all_dim": 1.0}
    inv_hf, af_hf = hf("yarn", 64, 163840, rp)
    sc = dict(rp, rope_type="yarn")
    cek("yarn DeepSeek-V3 θ'", (rope_inv_freq(64, 1e4, scaling=sc) - inv_hf).abs().max().item(), 0)
    cek("yarn DeepSeek-V3 attention_factor (mscale/mscale_all_dim)", abs(_attention_factor(sc) - af_hf), 0)

    # 5) llama3 (Llama 3.1 8B: θ 500.000, head 128, factor 8, low 1, high 4, L_orig 8192)
    rp = {"rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 8192}
    inv_hf, _ = hf("llama3", 128, 131072, rp)
    inv0 = rope_inv_freq(128, 5e5)
    inv_my = rope_inv_freq(128, 5e5, scaling=dict(rp, rope_type="llama3"))
    cek("llama3 Llama 3.1", (inv_my - inv_hf).abs().max().item(), 0)
    r = inv_my / inv0
    print(f"    llama3: tetap {int((r == 1).sum())}, dibagi 8 {int(torch.isclose(r, torch.tensor(1 / 8)).sum())}, "
          f"dihaluskan {int(((r < 1) & ~torch.isclose(r, torch.tensor(1 / 8))).sum())}")

    # 6) build_rope_cache: bentuk, float32, dan suhu YaRN ikut di cos/sin
    sc_g = dict(rope_type="yarn", factor=32.0, original_max_position_embeddings=4096, beta_fast=32.0, beta_slow=1.0,
                truncate=False)
    cos, sin = build_rope_cache(4096, 64, 150000.0, scaling=sc_g)
    amp = (cos ** 2 + sin ** 2).sqrt().mean().item()
    print("    cache YaRN:", tuple(cos.shape), cos.dtype, f"| sqrt(cos²+sin²) rata-rata {amp:.6f}")
    cek("suhu YaRN di cos/sin = 0,1·ln 32 + 1", abs(amp - (0.1 * math.log(32) + 1)), 1e-6)

    # 7) partial rotary 0,25: hanya 16 dari 64 dimensi diputar, sisanya diteruskan
    cos, sin = build_rope_cache(32, 64, partial_rotary_factor=0.25)
    x = torch.randn(1, 2, 32, 64)
    y = apply_rope(x, cos, sin)
    print("    partial 0,25: cos", tuple(cos.shape), "→ rot_dim", 2 * cos.shape[-1])
    cek("partial: dimensi 16..63 tidak berubah", (y[..., 16:] - x[..., 16:]).abs().max().item(), 0)

    # 8) KV cache: memutar 3 token terakhir dengan positions = 7 + arange(3) = memutar seluruh barisan lalu memotong
    cos, sin = build_rope_cache(64, 8)
    xf = torch.randn(2, 4, 10, 8)
    full = apply_rope(xf, cos, sin)
    tail = apply_rope(xf[:, :, 7:], cos, sin, positions=(7 + torch.arange(3)).expand(2, 3))
    cek("offset KV cache (positions 7..9)", (full[:, :, 7:] - tail).abs().max().item(), 0)

    # 9) sifat relatif float32 pada head 8 (model 260K): skor (m, n) vs (m+Δ, n+Δ)
    q, k = torch.randn(8), torch.randn(8)
    cos, sin = build_rope_cache(600, 8)
    R = lambda v, m: apply_rope(v.view(1, 1, 1, 8), cos[m:m + 1], sin[m:m + 1]).view(8)  # noqa: E731
    base_s = float(R(q, 12) @ R(k, 5))
    dev = max(abs(float(R(q, 12 + d) @ R(k, 5 + d)) - base_s) for d in [1, 10, 100, 500])
    cek("relatif float32 (12,5) vs geser +1..+500", dev, 1e-5)

    # 10) RotaryEmbedding: q dan k diputar, bentuk tetap
    re = RotaryEmbedding(head_dim=8, max_seq_len=512)
    qq, kk = re(torch.randn(1, 8, 16, 8), torch.randn(1, 4, 16, 8))
    print("    RotaryEmbedding:", tuple(qq.shape), tuple(kk.shape), "| buffer cos", tuple(re.cos.shape))

    print("SEMUA LOLOS" if not GAGAL else f"GAGAL: {GAGAL}")
    sys.exit(1 if GAGAL else 0)


if __name__ == "__main__":
    main()
