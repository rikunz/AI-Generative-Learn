r"""Causal self-attention (MHA/GQA) dengan dukungan RoPE dan KV cache.

Pemilik: M10 Self-attention · rancangan: research/R10-self-attention.md §11.2; keputusan antarmuka FOUNDATION-SPEC §3.4 (gelombang 2).
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M10 (25 Des 2026). Nama dan signature
publik tidak diubah karena dipakai: M12 (blocks), M13 (model), M17 (attention_variants), M38, M41 (nama modul c_attn/c_proj).
Tingkat verifikasi: [smoke] — modules/m10-self-attention/code/uji_attention.py (< 60 detik CPU).
Dependensi inti hanya torch (FOUNDATION-SPEC §3.4).

Bentuk: x (B, T, C) → (B, T, C). Proyeksi Q|K|V digabung di c_attn: Linear(n_embd, (n_head + 2·n_kv_head)·hd);
untuk MHA (n_kv_head == n_head) ukurannya 3·n_embd seperti nanoGPT dan GPT-2. RoPE memakai konvensi pasangan
bertetangga (llama2.c) dari rope.py (milik M11); modul ini hanya memanggilnya.

Ringkasan alur (penjelasan lengkap: M10 bagian "Implementasi"):
    qkv = c_attn(x)                       (B, T, (h + 2·h_kv)·hd)
    q, k, v                               (B, h, T, hd), (B, h_kv, T, hd), (B, h_kv, T, hd)
    [RoPE pada q, k]  [tulis k, v ke cache pada posisi start_pos]
    y = softmax(q kᵀ / √hd + mask) v      (B, h, T, hd)      mask kausal rata kanan bawah
    y = c_proj(gabung head)               (B, T, C)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """config butuh: n_embd, n_head, n_kv_head (None = n_head), bias, dropout, style ("gpt2" | "llama": pakai RoPE)."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd harus habis dibagi n_head"
        self.n_head = config.n_head
        self.n_kv_head = getattr(config, "n_kv_head", None) or config.n_head
        assert self.n_head % self.n_kv_head == 0, "n_head harus kelipatan n_kv_head (GQA)"
        self.hd = config.n_embd // config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # satu matmul untuk ketiga proyeksi; urutan baris keluaran: Q (h·hd) | K (h_kv·hd) | V (h_kv·hd)
        self.c_attn = nn.Linear(config.n_embd, (self.n_head + 2 * self.n_kv_head) * self.hd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)        # W_O
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    @staticmethod
    def _mask_kausal(T: int, S: int, device=None) -> torch.Tensor:
        """Mask boolean (T, S) konvensi SDPA: True = boleh dilihat.
        Rata kanan bawah: query ke-i adalah posisi absolut (S − T + i), jadi boleh melihat key j ≤ S − T + i.
        Untuk T == S ini segitiga bawah biasa; untuk prefill sebagian / KV cache, query terakhir melihat semua key."""
        i = torch.arange(T, device=device)[:, None]
        j = torch.arange(S, device=device)[None, :]
        return j <= i + (S - T)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                cache: tuple[torch.Tensor, torch.Tensor] | None = None, start_pos: int = 0,
                return_attn: bool = False):
        """rope = (cos, sin) dari rope.build_rope_cache untuk posisi start_pos … start_pos+T−1.
        cache = (k_buf, v_buf) layer ini, berbentuk (B, n_kv_head, T_max, hd); diisi pada posisi start_pos.
        return_attn=True → (y, att) dengan att (B, n_head, T, T_total) dari jalur eksplisit (untuk lab/interpretability)."""
        B, T, C = x.shape
        H, Hkv, hd = self.n_head, self.n_kv_head, self.hd
        q, k, v = self.c_attn(x).split([H * hd, Hkv * hd, Hkv * hd], dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)                  # (B, H, T, hd)
        k = k.view(B, T, Hkv, hd).transpose(1, 2)                # (B, Hkv, T, hd)
        v = v.view(B, T, Hkv, hd).transpose(1, 2)                # (B, Hkv, T, hd)

        if rope is not None:                                     # posisi masuk lewat rotasi q dan k (M11)
            from .rope import apply_rope
            cos, sin = rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:                                    # KV cache: simpan k, v lalu pakai semua key s.d. posisi ini
            k_buf, v_buf = cache
            k_buf[:, :, start_pos:start_pos + T] = k
            v_buf[:, :, start_pos:start_pos + T] = v
            k, v = k_buf[:, :, :start_pos + T], v_buf[:, :, :start_pos + T]
        S = k.shape[2]                                           # jumlah key = T (tanpa cache) atau start_pos + T

        if return_attn:                                          # jalur eksplisit: bobot bisa dilihat
            if Hkv != H:                                         # GQA: tiap KV head dipakai H/Hkv query head berurutan
                k, v = k.repeat_interleave(H // Hkv, dim=1), v.repeat_interleave(H // Hkv, dim=1)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)      # (B, H, T, S)
            att = att.masked_fill(~self._mask_kausal(T, S, x.device), float("-inf")).softmax(dim=-1)   # diagonal selalu sah
            y = self.attn_dropout(att) @ v                       # (B, H, T, hd)
        else:                                                    # jalur cepat: kernel fused SDPA
            p, gqa = (self.dropout if self.training else 0.0), Hkv != H   # SDPA tidak mematikan dropout sendiri saat eval
            if S == T:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True, enable_gqa=gqa)
            else:                                                # KV cache: mask rata kanan bawah (T = 1: tanpa mask)
                m = None if T == 1 else self._mask_kausal(T, S, x.device)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=p, enable_gqa=gqa)
            att = None
        y = self.resid_dropout(self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C)))   # gabung head, W_O
        return (y, att) if return_attn else y
