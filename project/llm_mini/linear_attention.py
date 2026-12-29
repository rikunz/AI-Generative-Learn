r"""Linear attention berbasis delta rule bergating: memori berukuran tetap (DeltaNet, Gated DeltaNet).

Pemilik: M18 Attention konteks sejuta token · rancangan: research/R18-attention-sejuta-token.md §2.4, §4.4, §11.
Tingkat verifikasi: [dijalankan] uji kesetaraan rekuren = paralel (+ paritas dengan fungsi acuan transformers 5.27.1)
dan [smoke] training mainan ≤ 60 detik, keduanya di modules/m18-attention-sejuta-token/code/uji_linear_attention.py.
Dependensi: torch saja.

Konvensi state mengikuti paper Gated DeltaNet (Yang, Kautz & Hatamizadeh, arXiv 2412.06464, ICLR 2025):

    S berbentuk (B, H, d_v, d_k)
    S_t = S_{t-1} · α_t (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ          o_t = S_t q_t

Kode transformers (Qwen3.5) dan Kimi menyimpan TRANSPOSNYA, (B, H, d_k, d_v), dan mengalikan q dengan d_k^(−1/2)
di dalam fungsinya. Bandingkan dengan S.transpose(-1, -2) dan o / sqrt(d_k).

Isi berkas:
  linear_attention(q, k, v, mode, alpha, beta)     antarmuka stub Fase 0B: "plain" | "gated" | "delta"
  gated_delta_recurrent(q, k, v, alpha, beta, S0)  bentuk rekuren, satu langkah per token (dipakai saat decode)
  gated_delta_parallel(q, k, v, alpha, beta)       bentuk paralel T × T (sistem segitiga), untuk sekuens pendek
  GatedDeltaNet(d_model, n_heads, d_head, ...)     layer mixer urutan gaya Qwen3.5 (versi mini, tanpa kernel khusus)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------------------------
# 1. Antarmuka stub (nama dan signature dari orchestrator, tidak diubah)
# --------------------------------------------------------------------------------------------------------------
def linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mode: str = "plain", alpha=None, beta=None) -> torch.Tensor:
    """Bentuk rekurens S_t = α_t S_(t−1) + u_t k_tᵀ; mode "plain" | "gated" | "delta".

    q, k: (B, H, T, d_k)  ·  v: (B, H, T, d_v)  ·  alpha, beta: None, skalar, atau tensor (B, H, T).
      "plain": α = 1, u_t = v_t                       → linear attention polos, S_t = Σ v_i k_iᵀ (Katharopoulos dkk. 2020,
                                                         tanpa penyebut normalisasi; q dan k sebaiknya dinormalisasi L2)
      "gated": α_t dari argumen (default 1), u_t = v_t → peluruhan skalar per head, gaya Mamba-2
      "delta": u_t = β_t (v_t − α_t S_(t−1) k_t)       → delta rule (α = 1) atau gated delta rule (α < 1)
    Mengembalikan o: (B, H, T, d_v) dengan o_t = S_t q_t.
    """
    if mode not in ("plain", "gated", "delta"):
        raise ValueError(f"mode harus 'plain', 'gated', atau 'delta', bukan {mode!r}")
    B, H, T, _ = k.shape
    one = torch.ones(B, H, T, dtype=q.dtype, device=q.device)
    a = one if (mode == "plain" or alpha is None) else alpha * one     # skalar atau (B, H, T) → (B, H, T)
    if mode == "delta":
        b = one if beta is None else beta * one
        return gated_delta_recurrent(q, k, v, a, b)[0]
    # plain / gated: S_t = α_t S_(t−1) + v_t k_tᵀ  (tanpa koreksi delta)
    S = torch.zeros(B, H, v.shape[-1], k.shape[-1], dtype=q.dtype, device=q.device)
    outs = []
    for t in range(T):
        S = a[:, :, t, None, None] * S + torch.einsum("bhv,bhk->bhvk", v[:, :, t], k[:, :, t])
        outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
    return torch.stack(outs, dim=2)


# --------------------------------------------------------------------------------------------------------------
# 2. Gated delta rule: bentuk rekuren dan bentuk paralel
# --------------------------------------------------------------------------------------------------------------
def gated_delta_recurrent(q, k, v, alpha, beta, S0=None):
    """Bentuk rekuren gated delta rule. Biaya per token tetap: O(H · d_v · d_k), tidak bergantung pada t.

    q, k: (B, H, T, d_k), sebaiknya ternormalisasi L2 · v: (B, H, T, d_v) · alpha, beta: (B, H, T) · S0: (B, H, d_v, d_k) | None
    Mengembalikan (o, S): o (B, H, T, d_v) dan state akhir S (B, H, d_v, d_k).
    """
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=q.dtype, device=q.device) if S0 is None else S0.clone()
    outs = []
    for t in range(T):
        kt, vt, qt = k[:, :, t], v[:, :, t], q[:, :, t]
        S = alpha[:, :, t, None, None] * S                                   # 1) lupa: kecilkan semua isi state
        pred = torch.einsum("bhvk,bhk->bhv", S, kt)                          # 2) baca: apa yang diingat untuk k_t
        S = S + beta[:, :, t, None, None] * torch.einsum("bhv,bhk->bhvk", vt - pred, kt)   # 3) tulis koreksinya
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))                    # 4) keluaran o_t = S_t q_t
    return torch.stack(outs, dim=2), S


def gated_delta_parallel(q, k, v, alpha, beta, log_alpha=None, return_state=False):
    """Bentuk paralel (materialisasi T × T): hasilnya sama dengan bentuk rekuren, dihitung sekaligus.

    Dengan γ_t = Π_{j≤t} α_j dan u_t = β_t (v_t − α_t S_(t−1) k_t):
        S_t = Σ_{i≤t} (γ_t/γ_i) u_i k_iᵀ
        (I + diag(β) A) U = diag(β) V,      A_ti = (γ_t/γ_i) k_tᵀk_i untuk i < t (segitiga bawah tegas)
        O = ((Q Kᵀ) ⊙ Γ ⊙ M) U,             Γ_ti = γ_t/γ_i, M = mask kausal termasuk diagonal
    alpha harus > 0; bila log α sudah ada (mis. dari GatedDeltaNet), berikan lewat log_alpha agar tidak underflow.
    Mengembalikan o (B, H, T, d_v), atau (o, S_T) bila return_state=True.
    """
    T = k.shape[2]
    la = torch.log(alpha) if log_alpha is None else log_alpha
    logg = torch.cumsum(la, dim=-1)                                          # log γ_t, (B, H, T)
    diff = logg[..., :, None] - logg[..., None, :]                           # log(γ_t/γ_i), (B, H, T, T)
    incl = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=-1)
    G = torch.exp(diff.masked_fill(~incl, float("-inf")))                    # mask dulu: exp(+besar) tidak boleh meluap
    A = (k @ k.transpose(-1, -2)) * G * strict
    M = torch.eye(T, dtype=q.dtype, device=q.device) + beta[..., :, None] * A   # diagonal = 1
    U = torch.linalg.solve_triangular(M, beta[..., None] * v, upper=False)   # substitusi maju, tanpa invers
    o = ((q @ k.transpose(-1, -2)) * G) @ U                                  # G sudah nol di atas diagonal
    if not return_state:
        return o
    w = torch.exp(logg[..., -1:] - logg)                                     # γ_T/γ_i, (B, H, T)
    S = torch.einsum("bhtv,bht,bhtk->bhvk", U, w, k)                         # S_T = Σ_i (γ_T/γ_i) u_i k_iᵀ
    return o, S


# --------------------------------------------------------------------------------------------------------------
# 3. Layer GatedDeltaNet (versi mini dari parametrisasi Qwen3_5GatedDeltaNet, transformers 5.27.1)
# --------------------------------------------------------------------------------------------------------------
class GatedDeltaNet(nn.Module):
    """Mixer urutan linear: proyeksi q, k, v → (konvolusi kausal pendek) → L2-norm → gated delta rule → proyeksi keluar.

    β_t = σ(b_t);  log α_t = −exp(A_log) · softplus(a_t + dt_bias)  (gaya diskretisasi Mamba, jadi α_t ∈ (0, 1)).
    use_conv: konvolusi kausal depthwise kernel 4 + SiLU pada q, k, v (Qwen3.5: linear_conv_kernel_dim = 4).
    use_out_gate: keluaran dinormalisasi RMS lalu dikali SiLU(z_t) dari proyeksi tambahan (Qwen3.5: in_proj_z + norm).
    forward(x, mode="parallel" | "recurrent", state=None) → (y, state); state = {"S": (B, H, d_v, d_k), "conv": … | None}.
    Bila state diberikan, bentuk rekuren yang dipakai (melanjutkan dari state, seperti saat decode).
    """

    def __init__(self, d_model: int, n_heads: int, d_head: int, use_conv: bool = False, use_out_gate: bool = False, conv_kernel: int = 4):
        super().__init__()
        self.h, self.dh, self.kconv = n_heads, d_head, conv_kernel
        inner = n_heads * d_head
        self.qkv = nn.Linear(d_model, 3 * inner, bias=False)
        self.a = nn.Linear(d_model, n_heads, bias=False)                     # → α (lupa)
        self.b = nn.Linear(d_model, n_heads, bias=False)                     # → β (kekuatan tulis)
        self.A_log = nn.Parameter(torch.zeros(n_heads))
        self.dt_bias = nn.Parameter(torch.zeros(n_heads))
        self.conv = nn.Conv1d(3 * inner, 3 * inner, conv_kernel, groups=3 * inner, bias=False) if use_conv else None
        self.z = nn.Linear(d_model, inner, bias=False) if use_out_gate else None
        self.norm = nn.RMSNorm(d_head, eps=1e-6) if use_out_gate else None
        self.out = nn.Linear(inner, d_model, bias=False)

    def _short_conv(self, u, conv_state):
        """Konvolusi kausal depthwise atas sumbu waktu. u: (B, T, C). conv_state: (B, C, K−1) atau None."""
        Bz, T, C = u.shape
        x = u.transpose(1, 2)                                                # (B, C, T)
        pad = torch.zeros(Bz, C, self.kconv - 1, dtype=u.dtype, device=u.device) if conv_state is None else conv_state
        x = torch.cat([pad, x], dim=-1)                                      # (B, C, T + K − 1)
        new_state = x[..., -(self.kconv - 1):].clone()
        y = F.conv1d(x, self.conv.weight, groups=C)                          # (B, C, T)
        return F.silu(y).transpose(1, 2), new_state

    def forward(self, x: torch.Tensor, mode: str = "parallel", state=None):
        Bz, T, _ = x.shape
        u = self.qkv(x)                                                      # (B, T, 3·H·d)
        conv_state = None
        if self.conv is not None:
            u, conv_state = self._short_conv(u, None if state is None else state.get("conv"))
        q, k, v = u.view(Bz, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)   # masing-masing (B, H, T, d)
        q = F.normalize(q, dim=-1) / math.sqrt(self.dh)                      # L2-norm lalu skala d^(−1/2), seperti kode HF
        k = F.normalize(k, dim=-1)
        log_a = (-self.A_log.exp() * F.softplus(self.a(x) + self.dt_bias)).transpose(1, 2)   # log α ≤ 0, (B, H, T)
        beta = torch.sigmoid(self.b(x)).transpose(1, 2)                      # (B, H, T)
        if mode == "parallel" and state is None:
            o, S = gated_delta_parallel(q, k, v, None, beta, log_alpha=log_a, return_state=True)
        elif mode in ("parallel", "recurrent"):
            o, S = gated_delta_recurrent(q, k, v, log_a.exp(), beta, None if state is None else state["S"])
        else:
            raise ValueError(f"mode harus 'parallel' atau 'recurrent', bukan {mode!r}")
        o = o.transpose(1, 2)                                                # (B, T, H, d_v)
        if self.z is not None:
            gate = F.silu(self.z(x)).view(Bz, T, self.h, self.dh)
            o = self.norm(o) * gate
        y = self.out(o.reshape(Bz, T, -1))
        return y, {"S": S, "conv": conv_state}

    @staticmethod
    def state_numel(n_heads: int, d_head: int) -> int:
        """Angka di state satu layer per sekuens: H · d_v · d_k. Tidak bergantung pada panjang konteks."""
        return n_heads * d_head * d_head


if __name__ == "__main__":
    # cek cepat (< 1 detik): rekuren = paralel pada sekuens pendek, float64
    torch.manual_seed(0)
    B, H, T, dk, dv = 2, 3, 37, 16, 8
    q = F.normalize(torch.randn(B, H, T, dk, dtype=torch.float64), dim=-1)
    k = F.normalize(torch.randn(B, H, T, dk, dtype=torch.float64), dim=-1)
    v = torch.randn(B, H, T, dv, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64) + 3)
    beta = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64))
    o_rec, S_rec = gated_delta_recurrent(q, k, v, alpha, beta)
    o_par, S_par = gated_delta_parallel(q, k, v, alpha, beta, return_state=True)
    print("max|rekuren - paralel| keluaran =", (o_rec - o_par).abs().max().item(), "| state =", (S_rec - S_par).abs().max().item())
