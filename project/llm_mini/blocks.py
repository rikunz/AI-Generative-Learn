r"""Komponen blok Transformer: RMSNorm, MLP (GPT-2), SwiGLU (Llama), Block pre-norm.

Pemilik: M12 Blok Transformer · rancangan: research/R12-blok-transformer.md §11; penyeragaman Block(config) oleh orchestrator agar cocok dengan R13.
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M12 (25 Des 2026). Nama dan signature
publik tidak diubah karena dipakai: M13 (model), M19 (MoE mengganti mlp), M23 (LoRA menarget c_fc/w1/w2/w3), M41/M42 (nama modul).
Tingkat verifikasi: [smoke] — modules/m12-blok-transformer/code/uji_blocks.py (< 60 detik CPU, tanpa training sungguhan).
Dependensi inti hanya torch (FOUNDATION-SPEC §3.4).

Nama atribut mengikuti nanoGPT/llama2.c supaya pemuatan bobot dan target LoRA seragam: MLP → c_fc, c_proj;
SwiGLU → w1 (gate), w3 (up), w2 (down): y = w2(silu(w1 x) · w3 x); Block → ln_1, attn, ln_2, mlp.
R12 mengusulkan Block dengan argumen eksplisit; M13 membangun blok dari GPTConfig, jadi antarmukanya Block(config).

Inti satu blok pre-norm (penjelasan lengkap: M12 bagian "Residual stream" dan "Normalisasi"):
    x = x + attn(ln_1(x))      # baca stream lewat norm, hitung, TAMBAHKAN kembali (stream tidak diganti)
    x = x + mlp(ln_2(x))
Preset dipilih dari config.style: "gpt2" → LayerNorm + MLP GELU(tanh) 4d; "llama" → RMSNorm + SwiGLU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention


class RMSNorm(nn.Module):
    """weight = ones(dim); dihitung dalam float32 lalu di-cast kembali, dikalikan weight."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = x / sqrt(mean(x²) + eps) · weight. eps berada DI DALAM akar (sama dengan llama2.c, HF Llama, torch.nn.RMSNorm).
        # Statistik dihitung di float32 agar stabil untuk input bf16/fp16; hasil di-cast ke dtype input SEBELUM dikali
        # weight (urutan HF LlamaRMSNorm dan llama2.c). Tidak ada pengurangan rata-rata dan tidak ada bias: d parameter.
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


class MLP(nn.Module):
    """Gaya GPT-2: c_fc Linear(d, d_ff) → GELU(tanh) → c_proj Linear(d_ff, d) → dropout."""

    def __init__(self, dim: int, hidden_dim: int | None = None, bias: bool = True, dropout: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim                      # rasio 4 seperti Transformer 2017 dan GPT-2
        self.c_fc = nn.Linear(dim, hidden_dim, bias=bias)       # naik: d → d_ff   (d·d_ff + d_ff parameter)
        self.c_proj = nn.Linear(hidden_dim, dim, bias=bias)     # turun: d_ff → d  (d_ff·d + d parameter)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GPT-2 memakai aproksimasi tanh dari GELU ("gelu_new"); selisih dengan GELU eksak ≤ 4,73e-4.
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class SwiGLU(nn.Module):
    """w2(silu(w1 x) · w3 x), tanpa bias. hidden_dim None → int(2·4·dim/3) dibulatkan ke atas ke kelipatan multiple_of (dim 64 → 172)."""

    def __init__(self, dim: int, hidden_dim: int | None = None, multiple_of: int = 4, dropout: float = 0.0):
        super().__init__()
        if hidden_dim is None:
            # Kesetaraan parameter dengan FFN rasio 4: 3·d·d_ff = 8·d² → d_ff = 8d/3, lalu dibulatkan (aturan llama2.c).
            hidden_dim = int(2 * 4 * dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)        # gate (HF: gate_proj)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)        # down (HF: down_proj)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)        # up   (HF: up_proj)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gerbang silu(w1 x) menentukan seberapa banyak "nilai" w3 x diteruskan; hasilnya boleh negatif.
        # Menukar w1 dan w3 mengubah hasil (gerbang vs nilai), jadi urutannya penting saat memuat bobot.
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    """Pre-norm: x = x + attn(ln_1(x)); x = x + mlp(ln_2(x)). config: GPTConfig (model.py); attn boleh diinjeksi."""

    def __init__(self, config, attn: nn.Module | None = None):
        super().__init__()
        d, eps = config.n_embd, getattr(config, "norm_eps", 1e-5)
        style = getattr(config, "style", "gpt2")
        if style == "gpt2":
            # LayerNorm dengan γ dan β (2d parameter); bias=False → hanya γ.
            self.ln_1 = nn.LayerNorm(d, eps=eps, bias=config.bias)
            self.ln_2 = nn.LayerNorm(d, eps=eps, bias=config.bias)
            self.mlp = MLP(d, getattr(config, "d_ff", None), bias=config.bias, dropout=config.dropout)
        elif style == "llama":
            self.ln_1 = RMSNorm(d, eps)
            self.ln_2 = RMSNorm(d, eps)
            self.mlp = SwiGLU(d, getattr(config, "d_ff", None), dropout=config.dropout)
        else:
            raise ValueError(f"style tidak dikenal: {style!r} (pilih 'gpt2' atau 'llama')")
        # Attention milik M10 (attention.py). Modul pengganti harus menerima (x, rope=, cache=, start_pos=).
        self.attn = attn if attn is not None else CausalSelfAttention(config)

    def forward(self, x: torch.Tensor, rope=None, cache=None, start_pos: int = 0) -> torch.Tensor:
        """x (B, T, d) → (B, T, d). rope = (cos, sin) untuk posisi start_pos…; cache = (k_buf, v_buf) lapis ini."""
        x = x + self.attn(self.ln_1(x), rope=rope, cache=cache, start_pos=start_pos)   # sublayer 1: baca → hitung → tambah
        x = x + self.mlp(self.ln_2(x))                                                  # sublayer 2: baca → hitung → tambah
        return x
