r"""Tangga konfigurasi untuk project/configs/README.md: jumlah parameter dicocokkan dengan GPT kursus (M13),
lalu FLOPs per token, memori state AdamW, dan perkiraan GPU-jam (M16 · s-flops, s-memori).

Tingkat verifikasi: [dijalankan] — model dibangun di device "meta" (shape saja, tanpa memori), < 5 detik.
Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\konfigurasi_param.py
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))
import torch

from llm_mini.model import CONFIGS, GPT, GPTConfig

torch.set_num_threads(4)
TANGGA = {
    "smoke": CONFIGS["smoke"], "mini": CONFIGS["mini"], "stories260k": CONFIGS["stories260k"], "gpt2": CONFIGS["gpt2-small"],
    # head medium/large/xl dari config.json resmi openai-community/gpt2-{medium,large,xl} (dibuka 25 Des 2026)
    "gpt2-medium": GPTConfig(vocab_size=50257, block_size=1024, n_layer=24, n_head=16, n_embd=1024),
    "gpt2-large": GPTConfig(vocab_size=50257, block_size=1024, n_layer=36, n_head=20, n_embd=1280),
    "gpt2-xl": GPTConfig(vocab_size=50257, block_size=1024, n_layer=48, n_head=25, n_embd=1600),
}
H100, MFU = 989e12, 0.40                     # puncak bf16 dense H100 SXM; MFU aturan praktis
print(f"{'nama':12s} {'L':>3s} {'d':>5s} {'H':>3s} {'T':>5s} {'V':>6s} {'parameter':>14s} {'rumus':>14s} "
      f"{'6N FLOPs/token':>15s} {'state 16N':>10s} {'D=20N':>9s} {'GPU-jam H100':>12s}")
for nama, c in TANGGA.items():
    with torch.device("meta"):
        n = GPT(c).num_params()
    d, L, V, T = c.n_embd, c.n_layer, c.vocab_size, c.block_size
    rumus = V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d if c.style == "gpt2" else None   # embedding diikat (M12)
    D = 20 * n                               # "20 token per parameter" (aturan praktis Chinchilla, bukan hukum)
    gj = 6 * n * D / (H100 * MFU * 3600)
    print(f"{nama:12s} {L:3d} {d:5d} {c.n_head:3d} {T:5d} {V:6d} {n:14,d} {rumus if rumus else '-':>14} "
          f"{6 * n:15.3g} {16 * n / 1e9:8.3f}GB {D:9.3g} {gj:12.3g}")
