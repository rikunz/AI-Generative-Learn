"""M11 · Contoh pemakaian project/llm_mini/rope.py di dalam attention (pola yang dipakai M13 dan M17).

Tingkat verifikasi: [dijalankan] — tensor acak kecil di CPU, < 5 detik termasuk impor torch. Tidak ada training.
Jalankan dari folder modules/m11-posisi/:  python code/contoh_rope_proyek.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rope import RotaryEmbedding, apply_rope, build_rope_cache  # noqa: E402

torch.set_num_threads(4)


def main() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=512)            # head 8 dan konteks 512, seperti model 260K
    q, k = torch.randn(1, 8, 5, 8), torch.randn(1, 4, 5, 8)        # (B, H, T, head_dim); GQA: 8 head q, 4 head k
    q_rot, k_rot = rope(q, k)                                       # posisi 0..4; jumlah head tidak berpengaruh
    print("q_rot", tuple(q_rot.shape), "| k_rot", tuple(k_rot.shape), "| buffer cos", tuple(rope.cos.shape),
          "| ikut state_dict:", "cos" in rope.state_dict())

    # KV cache: token ke-6 diputar dengan posisinya yang sebenarnya (5), bukan 0
    q6 = torch.randn(1, 8, 1, 8)
    satu = apply_rope(q6, rope.cos, rope.sin, positions=torch.tensor([[5]]))
    semua = apply_rope(torch.cat([q, q6], dim=2), rope.cos, rope.sin)[:, :, 5:]
    salah = apply_rope(q6, rope.cos, rope.sin)                      # tanpa positions → dianggap posisi 0
    print("posisi 5 lewat positions = hasil barisan penuh:", torch.allclose(satu, semua),
          "| tanpa positions sama?", torch.allclose(salah, semua))

    # value tidak pernah diputar: rope hanya menerima q dan k
    # YaRN (konfigurasi gpt-oss): suhu 0,1·ln 32 + 1 sudah terlipat ke cos/sin
    cos, sin = build_rope_cache(4096, 64, base=150000.0, scaling={
        "rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096,
        "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False})
    print("cache YaRN", tuple(cos.shape), "| |(cos, sin)| baris 0 =", round(float((cos[0] ** 2 + sin[0] ** 2).sqrt().mean()), 4))

    # partial rotary 0,5 pada head 16: hanya 8 dimensi pertama diputar
    cos_p, sin_p = build_rope_cache(32, 16, partial_rotary_factor=0.5)
    x = torch.randn(1, 2, 32, 16)
    y = apply_rope(x, cos_p, sin_p)
    print("partial 0,5: tabel", tuple(cos_p.shape), "| dimensi 8..15 utuh:", torch.equal(y[..., 8:], x[..., 8:]))


if __name__ == "__main__":
    main()
