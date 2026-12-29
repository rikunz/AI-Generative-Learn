r"""FLOPs training: forward vs forward+backward terukur (FlopCounterMode) dibanding aturan 6ND, lalu rantai
FLOPs → GPU-jam → hari → biaya (M16 · s-flops, s-biaya).

Tingkat verifikasi: [dijalankan] — penghitung FLOPs pada model GPT kursus (project/llm_mini/model.py, M13);
GPT-2 small dibangun di device "meta" (hanya shape, tanpa alokasi memori). Tidak ada training. ±5–20 detik.

Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\hitung_flops.py
    ..\..\.work\venv\Scripts\python.exe code\hitung_flops.py --N 70e9 --D 2e12 --peak 312e12 --gpu_jam 1720320 --harga 2
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode      # kartu fungsi milik M12

from llm_mini.model import GPT, GPTConfig                  # GPT kursus (M13), attention lewat SDPA

torch.set_num_threads(4)


def flops_fwd_bwd(model, idx):
    """Hitung FLOPs forward saja, lalu forward + backward, untuk satu batch idx (B, T)."""
    with FlopCounterMode(display=False) as fc:
        _, loss = model(idx, idx)
    fwd = fc.get_total_flops()
    with FlopCounterMode(display=False) as fc2:
        _, loss = model(idx, idx)
        loss.backward()
    return fwd, fc2.get_total_flops()


def bagian_1_flops():
    print("== FLOPs terukur vs 6ND (D = token dalam satu batch)")
    kasus = [("mini (L 2, d 32, V 88, T 32)", GPTConfig(vocab_size=88, block_size=32, n_layer=2, n_head=2, n_embd=32), 16, False),
             ("d 256, L 4, V 512, T 256", GPTConfig(vocab_size=512, block_size=256, n_layer=4, n_head=8, n_embd=256), 4, False),
             ("GPT-2 small, T 1.024 (meta)", GPTConfig(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768), 1, True)]
    for nama, cfg, B, meta in kasus:
        torch.manual_seed(0)
        if meta:
            with torch.device("meta"):                       # shape saja: 124 juta parameter tanpa memori
                m = GPT(cfg)
                idx = torch.randint(0, cfg.vocab_size, (B, cfg.block_size))
        else:
            m = GPT(cfg)
            idx = torch.randint(0, cfg.vocab_size, (B, cfg.block_size))
        N, D = m.num_params(), B * cfg.block_size
        for jalur in (("math",) if meta else ("math", "flash")):
            if jalur == "math":
                with sdpa_kernel(SDPBackend.MATH):              # paksa attention eksplisit (matmul + softmax)
                    fwd, tot = flops_fwd_bwd(m, idx)
            else:                                               # kernel SDPA fused bawaan CPU
                fwd, tot = flops_fwd_bwd(m, idx)
            print(f"{nama:30s} {jalur:5s} N={N:>11,d} D={D:>5d} fwd={fwd:>16,d} fwd+bwd={tot:>16,d} "
                  f"rasio={tot / fwd:.4f} (fwd+bwd)/6ND={tot / (6 * N * D):.4f}")
        # rincian forward: 2 × (bobot matmul) × D + attention penuh 4·L·T·d per token
        w_mm = sum(p.numel() for n, p in m.named_parameters() if p.dim() == 2 and "wpe" not in n)
        attn = 4 * cfg.n_layer * cfg.block_size * cfg.n_embd * D
        print(f"{'':30s} cek forward: 2·W_matmul·D + 4·L·T·d·D = 2·{w_mm:,d}·{D} + {attn:,d} = {2 * w_mm * D + attn:,d}")


def gpu_jam(F, peak, mfu):
    """GPU-jam = FLOPs / (puncak FLOP/s × MFU × 3.600)."""
    return F / (peak * mfu * 3600.0)


def bagian_2_biaya():
    print("\n== Rantai biaya (vektor uji lab-biaya-training)")
    F = 6 * 70e9 * 2e12
    mfu = F / (1720320 * 3600 * 312e12)
    print(f"Llama 2 70B : 6ND = {F:.4g} FLOPs; 1.720.320 GPU-jam A100 (312 TFLOPS) → MFU implisit {mfu:.4f}; "
          f"× $2 = ${1720320 * 2:,.0f}")
    F = 6 * 405e9 * 15.6e12
    gj = gpu_jam(F, 989e12, 0.40)
    print(f"Llama 3 405B: 6ND = {F:.4g}; H100 989 TFLOPS, MFU 0,40 → {gj:.4g} GPU-jam; ${gj * 2:.4g} pada $2; "
          f"{gj / (16384 * 24):.2f} hari dengan 16.384 GPU; kartu model 30,84 juta GPU-jam → MFU efektif "
          f"{F / (30.84e6 * 3600 * 989e12):.3f}")
    F = 6 * 37e9 * 14.8e12
    per_gpu = F / (2664000 * 3600)
    print(f"DeepSeek-V3 : 6·N_aktif·D = {F:.4g}; 2.664.000 GPU-jam → {per_gpu:.4g} FLOP/s per GPU = "
          f"{per_gpu / 989e12:.4f} dari 989 TFLOPS (bf16) atau {per_gpu / 1978e12:.4f} dari 1.978 TFLOPS (FP8)")
    F = 6 * 174.6e9 * 300e9
    gj = gpu_jam(F, 312e12, 0.40)
    print(f"GPT-3 (hipotetis di A100, MFU 0,40): {F:.4g} FLOPs; {gj:.4g} GPU-jam; ${gj * 2:,.0f} pada $2")
    F, det = 4.3307841312289460e19, 10949
    per_gpu = F / (8 * det)
    print(f"nanochat    : {F:.5g} FLOPs dalam {det} s di 8×H100 → {per_gpu:.4g} FLOP/s/GPU, MFU {per_gpu / 989e12:.4f}; "
          f"{8 * det / 3600:.2f} GPU-jam; ${8 * det / 3600 * 3:.2f} pada $3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=float, help="parameter (aktif, untuk MoE)")
    ap.add_argument("--D", type=float, help="token training")
    ap.add_argument("--peak", type=float, default=989e12, help="FLOP/s puncak per GPU (H100 bf16 dense: 989e12)")
    ap.add_argument("--mfu", type=float, default=0.40)
    ap.add_argument("--harga", type=float, default=2.0, help="USD per GPU-jam")
    ap.add_argument("--n_gpu", type=int, default=1)
    ap.add_argument("--gpu_jam", type=float, help="mode terbalik: GPU-jam resmi → MFU implisit")
    a = ap.parse_args()
    if a.N and a.D:
        F = 6 * a.N * a.D
        if a.gpu_jam:
            print(f"6ND = {F:.4g} FLOPs; MFU implisit = {F / (a.gpu_jam * 3600 * a.peak):.4f}; biaya ${a.gpu_jam * a.harga:,.0f}")
        else:
            gj = gpu_jam(F, a.peak, a.mfu)
            print(f"6ND = {F:.4g} FLOPs; {gj:,.0f} GPU-jam; {gj / (a.n_gpu * 24):,.1f} hari dengan {a.n_gpu} GPU; "
                  f"${gj * a.harga:,.0f}")
    else:
        bagian_1_flops()
        bagian_2_biaya()
