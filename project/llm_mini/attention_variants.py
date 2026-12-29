r"""Varian attention: MHA/GQA/MQA eksplisit, sliding window dengan cache bergulir, dan MLA (KV laten + RoPE terpisah).

Pemilik: M17 Efisiensi attention · rancangan: research/R17-efisiensi-attention.md §4.5 dan §11.
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M17 (25 Des 2026). Nama dan signature
publik `VariantAttention(d, n_head, n_kv_head, kind, window, latent_dim)` tidak diubah karena dipakai: M18, M38, M39.
Tingkat verifikasi: [smoke] — uji forward (tanpa training) modules/m17-efisiensi-attention/code/uji_attention_variants.py,
< 10 detik CPU. Dependensi inti hanya torch (FOUNDATION-SPEC §3.4).

Dibangun di atas antarmuka `attention.CausalSelfAttention` (M10), bukan menggantinya:
- nama modul sama (`c_attn`, `c_proj`) dan tata letak Q|K|V sama, sehingga `load_state_dict` dari CausalSelfAttention
  berjalan apa adanya untuk kind mha/gqa/mqa/swa;
- `forward(x, rope=None, cache=None, start_pos=0, return_attn=False)` sama; RoPE memakai `rope.apply_rope` (M11).

Empat jenis (kind):
    "mha"  n_kv_head dipaksa = n_head            cache per token per layer 2·n_head·hd elemen
    "gqa"  n_kv_head membagi n_head              2·n_kv_head·hd     (query head h memakai KV head h // (n_head/n_kv_head))
    "mqa"  n_kv_head dipaksa = 1                 2·hd
    "swa"  gqa + jendela wajib (window = W)      2·n_kv_head·hd, tetapi hanya W token terakhir yang dibutuhkan
    "mla"  latent_dim = d_c wajib                d_c + d_rope  (laten + satu kunci RoPE bersama; DeepSeek-V2 §2.1)
`window` juga boleh dipakai bersama mha/gqa/mqa. Konvensi jendela = transformers: query di posisi i melihat key j bila
0 <= i − j < W (W kunci termasuk dirinya). Paper Mistral menulis "i − W … i" (W + 1 posisi); selisih satu ini disengaja.

Cache (tuple, seperti CausalSelfAttention):
    attention penuh  (k_buf, v_buf) berbentuk (B, n_kv_head, T_max, hd); token di posisi p disimpan di slot p
    jendela          (k_buf, v_buf) berbentuk (B, n_kv_head, S, hd) dengan S >= W − 1; slot = p mod S (rolling buffer)
    MLA              (c_buf, kr_buf) berbentuk (B, T_max, d_c) dan (B, T_max, d_rope)
Pakai `new_cache(batch, max_len)` agar bentuknya benar.

Contoh:
    >>> attn = VariantAttention(d=64, n_head=8, n_kv_head=2, kind="gqa")
    >>> attn.cache_elements_per_token()             # 2 · 2 · 8
    32
    >>> mla = VariantAttention(d=64, n_head=8, kind="mla", latent_dim=16)
    >>> mla.cache_elements_per_token()              # d_c + d_rope = 16 + 4
    20
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention
from .rope import apply_rope

__all__ = ["KINDS", "VariantAttention", "sliding_window_mask", "kv_cache_bytes"]

KINDS = ("mha", "gqa", "mqa", "swa", "mla")


def _mask_posisi(pos_q: torch.Tensor, pos_k: torch.Tensor, window: int | None) -> torch.Tensor:
    """Mask boolean (T_q, T_k), True = boleh dilihat: 0 <= pos_q − pos_k (< window bila ada jendela)."""
    jarak = pos_q[:, None] - pos_k[None, :]
    ok = jarak >= 0
    return ok & (jarak < window) if window is not None else ok


def sliding_window_mask(T_q: int, T_k: int, window: int | None, device=None) -> torch.Tensor:
    """Mask (T_q, T_k) untuk key berurutan 0 … T_k − 1; query ke-i berada di posisi absolut T_k − T_q + i
    (rata kanan bawah, seperti CausalSelfAttention._mask_kausal). window=None = causal penuh."""
    pos_q = torch.arange(T_k - T_q, T_k, device=device)
    return _mask_posisi(pos_q, torch.arange(T_k, device=device), window)


def kv_cache_bytes(n_layers: int, n_kv_head: int, head_dim: int, T: int, batch: int = 1, bytes_per_el: float = 2,
                   window: int | None = None, latent: tuple[int, int] | None = None) -> float:
    """Byte KV cache satu model homogen. latent = (d_c, d_rope) untuk MLA (n_kv_head dan head_dim diabaikan).
    Attention penuh: 2 · L · n_kv · hd · T · B · b. Jendela: T diganti min(T, window).
    >>> kv_cache_bytes(32, 8, 128, 131072)          # Llama 3.1 8B, bf16: 16 GiB
    17179869184"""
    if latent is not None:
        return (latent[0] + latent[1]) * n_layers * T * batch * bytes_per_el
    t = T if window is None else min(T, window)
    return 2 * n_layers * n_kv_head * head_dim * t * batch * bytes_per_el


class VariantAttention(nn.Module):
    """Dibangun di atas antarmuka attention.CausalSelfAttention (n_kv_head, rope, cache, start_pos), bukan menggantinya."""

    def __init__(self, d: int = 64, n_head: int = 8, n_kv_head: int = 8, kind: str = "gqa", window: int | None = None,
                 latent_dim: int | None = None):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r} tidak dikenal; pilih salah satu dari {KINDS}")
        if d % n_head:
            raise ValueError("d harus habis dibagi n_head")
        if kind == "swa" and window is None:
            raise ValueError("kind='swa' butuh window (lebar jendela W)")
        if window is not None and window < 1:
            raise ValueError("window minimal 1 (hanya dirinya sendiri)")
        self.kind, self.d, self.n_head, self.hd, self.window = kind, d, n_head, d // n_head, window
        if kind == "mla":
            if latent_dim is None:
                raise ValueError("kind='mla' butuh latent_dim (d_c, ukuran laten yang disimpan di cache)")
            if window is not None:
                raise ValueError("versi pendidikan ini tidak menggabungkan MLA dengan jendela")
            self.n_kv_head = None
            self.d_c = latent_dim
            self.d_rope = max(2, (self.hd // 2) // 2 * 2)          # d_h^R = d_h / 2 seperti DeepSeek-V2 (genap)
            hd, dr = self.hd, self.d_rope
            self.q_proj = nn.Linear(d, n_head * (hd + dr), bias=False)    # per head: q^C (hd) | q^R (d_rope)
            self.kv_down = nn.Linear(d, latent_dim + dr, bias=False)      # W^DKV dan W^KR digabung: [c^KV ; k^R]
            self.kv_up = nn.Linear(latent_dim, n_head * 2 * hd, bias=False)  # per head: W^UK (hd) | W^UV (hd)
            self.c_proj = nn.Linear(n_head * hd, d, bias=False)           # W^O
            self.absorb = False     # True = jalur inferensi "absorb": skor dihitung langsung terhadap laten
        else:
            if kind == "mha":
                n_kv_head = n_head
            elif kind == "mqa":
                n_kv_head = 1
            if n_head % n_kv_head:
                raise ValueError("n_head harus kelipatan n_kv_head (GQA)")
            self.n_kv_head = n_kv_head
            # tata letak sama dengan CausalSelfAttention: baris keluaran Q (h·hd) | K (h_kv·hd) | V (h_kv·hd)
            self.c_attn = nn.Linear(d, (n_head + 2 * n_kv_head) * self.hd, bias=False)
            self.c_proj = nn.Linear(d, d, bias=False)

    # ------------------------------------------------------------------ utilitas
    def cache_elements_per_token(self) -> int:
        """Angka yang disimpan per token per layer (kalikan byte per elemen untuk memori)."""
        if self.kind == "mla":
            return self.d_c + self.d_rope
        return 2 * self.n_kv_head * self.hd

    def new_cache(self, batch: int, max_len: int | None = None, dtype=torch.float32, device=None):
        """Buffer cache kosong. Jendela tanpa max_len → rolling buffer berukuran W (Mistral)."""
        if self.kind == "mla":
            if max_len is None:
                raise ValueError("MLA butuh max_len")
            return (torch.zeros(batch, max_len, self.d_c, dtype=dtype, device=device),
                    torch.zeros(batch, max_len, self.d_rope, dtype=dtype, device=device))
        S = max_len if max_len is not None else self.window
        if S is None:
            raise ValueError("attention penuh butuh max_len")
        shape = (batch, self.n_kv_head, S, self.hd)
        return torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                cache: tuple[torch.Tensor, torch.Tensor] | None = None, start_pos: int = 0, return_attn: bool = False):
        """x (B, T, d) → (B, T, d). rope = (cos, sin) untuk posisi start_pos … start_pos + T − 1 (untuk MLA dibangun
        dengan head_dim = d_rope). cache: lihat docstring modul. return_attn=True → (y, att) lewat jalur eksplisit."""
        if self.kind == "mla":
            return self._forward_mla(x, rope, cache, start_pos, return_attn)
        B, T, C = x.shape
        H, Hkv, hd = self.n_head, self.n_kv_head, self.hd
        q, k, v = self.c_attn(x).split([H * hd, Hkv * hd, Hkv * hd], dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)                       # (B, H, T, hd)
        k = k.view(B, T, Hkv, hd).transpose(1, 2)                     # (B, Hkv, T, hd)
        v = v.view(B, T, Hkv, hd).transpose(1, 2)
        if rope is not None:                                          # RoPE dipasang SEBELUM masuk cache (M11)
            cos, sin = rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        pos_q = torch.arange(start_pos, start_pos + T, device=x.device)
        if cache is None:
            pos_k = pos_q
        elif self.window is None:                                     # buffer linear: slot = posisi
            k_buf, v_buf = cache
            k_buf[:, :, start_pos:start_pos + T] = k
            v_buf[:, :, start_pos:start_pos + T] = v
            k, v = k_buf[:, :, :start_pos + T], v_buf[:, :, :start_pos + T]
            pos_k = torch.arange(start_pos + T, device=x.device)
        else:                                                         # rolling buffer: slot = posisi mod S
            k, v, pos_k = self._rolling(cache, k, v, start_pos, x.device)
        gqa = Hkv != H
        if return_attn:                                               # jalur eksplisit (bobot attention terlihat)
            if gqa:                                                   # head h memakai KV head h // (H / Hkv)
                k, v = k.repeat_interleave(H // Hkv, dim=1), v.repeat_interleave(H // Hkv, dim=1)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            att = att.masked_fill(~_mask_posisi(pos_q, pos_k, self.window), float("-inf")).softmax(dim=-1)
            y = att @ v
        else:
            if cache is None and self.window is None:                 # jalur yang sama persis dengan CausalSelfAttention
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=_mask_posisi(pos_q, pos_k, self.window), enable_gqa=gqa)
            att = None
        y = self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return (y, att) if return_attn else y

    def _rolling(self, cache, k, v, start_pos: int, device):
        """Gabungkan token lama di rolling buffer dengan token baru, lalu tulis token baru ke slot p mod S."""
        k_buf, v_buf = cache
        S, T = k_buf.shape[2], k.shape[2]
        if S < self.window - 1:
            raise ValueError(f"rolling buffer {S} slot terlalu kecil untuk jendela {self.window} (minimal W − 1)")
        n_lama = min(start_pos, S)                                    # token lama yang masih ada di buffer
        pos_lama = torch.arange(start_pos - n_lama, start_pos, device=device)
        slot = pos_lama % S
        k_all = torch.cat([k_buf[:, :, slot], k], dim=2)              # indeks fancy = salinan, aman sebelum ditimpa
        v_all = torch.cat([v_buf[:, :, slot], v], dim=2)
        pos_baru = torch.arange(start_pos, start_pos + T, device=device)
        tulis = slice(max(0, T - S), T)                               # bila T > S hanya S token terakhir yang tersisa
        k_buf[:, :, pos_baru[tulis] % S] = k[:, :, tulis]
        v_buf[:, :, pos_baru[tulis] % S] = v[:, :, tulis]
        return k_all, v_all, torch.cat([pos_lama, pos_baru])

    def _forward_mla(self, x, rope, cache, start_pos, return_attn):
        B, T, _ = x.shape
        H, hd, dr, dc = self.n_head, self.hd, self.d_rope, self.d_c
        qa = self.q_proj(x).view(B, T, H, hd + dr).transpose(1, 2)    # (B, H, T, hd + dr)
        q_c, q_r = qa[..., :hd], qa[..., hd:]
        lat = self.kv_down(x)                                         # (B, T, d_c + d_rope)
        c, k_r = lat[..., :dc], lat[..., dc:]                         # laten c^KV dan kunci posisi bersama k^R
        if rope is not None:                                          # RoPE hanya pada jalur posisi (decoupled RoPE)
            cos, sin = rope
            q_r = apply_rope(q_r, cos, sin)
            k_r = apply_rope(k_r.unsqueeze(1), cos, sin).squeeze(1)
        if cache is not None:                                         # yang disimpan: laten + kunci RoPE, bukan K dan V
            c_buf, kr_buf = cache
            c_buf[:, start_pos:start_pos + T] = c
            kr_buf[:, start_pos:start_pos + T] = k_r
            c, k_r = c_buf[:, :start_pos + T], kr_buf[:, :start_pos + T]
        S = c.shape[1]
        mask = _mask_posisi(torch.arange(start_pos, start_pos + T, device=x.device), torch.arange(S, device=x.device), None)
        scale = 1.0 / math.sqrt(hd + dr)                              # DeepSeek-V2: akar (d_h + d_h^R)
        if self.absorb or return_attn:
            W = self.kv_up.weight.view(H, 2 * hd, dc)                 # baris W^UK lalu W^UV per head
            W_uk, W_uv = W[:, :hd], W[:, hd:]                         # (H, hd, d_c)
            if self.absorb:                                           # q^C · W^UK c_j = (W^UKᵀ q^C) · c_j
                q_lat = torch.einsum("bhtd,hdc->bhtc", q_c, W_uk)     # query dibawa ke ruang laten
                s = q_lat @ c.unsqueeze(1).transpose(-2, -1)
            else:
                k_c = torch.einsum("bsc,hdc->bhsd", c, W_uk)
                s = q_c @ k_c.transpose(-2, -1)
            s = (s + q_r @ k_r.unsqueeze(1).transpose(-2, -1)) * scale  # (B, H, T, S): konten + posisi
            att = s.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            if self.absorb:                                           # Σ a_j W^UV c_j = W^UV (Σ a_j c_j)
                y = torch.einsum("bhtc,hdc->bhtd", att @ c.unsqueeze(1), W_uv)
            else:
                y = att @ torch.einsum("bsc,hdc->bhsd", c, W_uv)
        else:                                                         # jalur naif: bangun ulang K dan V dari laten
            kv = self.kv_up(c).view(B, S, H, 2 * hd).transpose(1, 2)  # (B, H, S, 2·hd)
            k = torch.cat([kv[..., :hd], k_r.unsqueeze(1).expand(B, H, S, dr)], dim=-1)
            q = torch.cat([q_c, q_r], dim=-1)
            y = F.scaled_dot_product_attention(q, k, kv[..., hd:].contiguous(), attn_mask=mask, scale=scale)
            att = None
        y = self.c_proj(y.transpose(1, 2).contiguous().view(B, T, H * hd))
        return (y, att) if return_attn else y


def _contoh_dari_causal(attn: CausalSelfAttention, window: int | None = None) -> VariantAttention:
    """Salin bobot CausalSelfAttention (M10) ke VariantAttention berukuran sama (dipakai uji kesetaraan)."""
    v = VariantAttention(attn.n_embd, attn.n_head, attn.n_kv_head, kind="gqa", window=window)
    v.load_state_dict({k: t for k, t in attn.state_dict().items() if k.startswith(("c_attn", "c_proj"))})
    return v
