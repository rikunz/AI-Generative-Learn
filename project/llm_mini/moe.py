r"""Mixture of Experts mainan: router top-k, shared expert, aux loss, bias bebas-aux, statistik beban.

Pemilik: M19 Mixture of Experts · rancangan: research/R19-mixture-of-experts.md §11.
Antarmuka dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M19 (25 Des 2026). Nama dan signature publik
`MoE(dim, n_experts, top_k, hidden_dim, balance, alpha, bias_update, score)` serta metode `forward`, `aux_loss`, `update_bias`,
`load_stats` tidak diubah karena dipakai: M20 (bedah konfigurasi), M38. Tambahan (keyword-only, opsional, default = perilaku
stub): `n_shared` (shared expert, DeepSeekMoE), `z_alpha` (router z-loss, ST-MoE), `norm_topk` (normalisasi bobot top-k).
Tingkat verifikasi: [smoke] — modules/m19-mixture-of-experts/code/uji_moe.py dan blok __main__ di bawah (< 60 detik CPU,
model dan data mainan; bukan training sungguhan). Dependensi inti hanya torch (FOUNDATION-SPEC §3.4).

Satu layer MoE menggantikan FFN di blok Transformer (M12 `Block.mlp`), dihitung per token secara independen:

    s = φ(W_r x)                         skor router; φ = softmax | sigmoid | sqrtsoftplus           (E skor per token)
    T = TopK(s + b, k)                   bias b HANYA ikut memilih (balance="bias"), tidak ikut membobot
    g_i = s_i / Σ_{j∈T} s_j              bobot gating dari skor asli (norm_topk); tanpa normalisasi: g_i = s_i
    y = Σ_{i∈T} g_i · E_i(x)  [+ Σ_j E_j^shared(x)]       expert = SwiGLU; expert di luar T tidak dihitung sama sekali

Tiga mode penyeimbang (`balance`):
    "none"  tanpa penyeimbang: mudah runtuh (expert collapse) karena expert populer makin sering dipilih
    "aux"   aux loss Switch: α·E·Σ_i f_i·P_i, f_i = porsi penugasan (tanpa gradien, dibagi T·k sehingga Σf = 1),
            P_i = rata-rata skor router ternormalisasi (bergradien). Nilai saat seimbang = α. CATATAN: transformers
            `load_balancing_loss_func` membagi f dengan T saja, sehingga nilai seimbangnya k·α (R19 §2.4).
    "bias"  tanpa aux loss (Wang dkk. 2024; DeepSeek-V3): sesudah optimizer.step(), panggil update_bias():
            b_i ← b_i + u·sign(c̄ − c_i). Bias disimpan sebagai buffer, jadi tidak pernah disentuh optimizer.

Tata letak bobot expert: tensor gabungan `w_gate_up` (E, d, 2f) dan `w_down` (E, f, d), sehingga satu expert = x @ w_gate_up[e]
→ [gate | up] → silu(gate)·up @ w_down[e]. `MixtralExperts` di transformers 5.27.1 menyimpan transposnya:
`gate_up_proj` (E, 2f, d) dan `down_proj` (E, d, f).

Contoh:
    >>> moe = MoE(dim=32, n_experts=8, top_k=2, balance="aux", alpha=0.01, n_shared=1)
    >>> y = moe(torch.randn(4, 10, 32))          # (B, T, d) -> (B, T, d)
    >>> loss = task_loss + moe.aux_loss()        # aux loss ditambahkan ke loss utama
    >>> moe.load_stats()["load"].sum()           # porsi penugasan per expert, jumlah 1
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import SwiGLU


class MoE(nn.Module):
    def __init__(self, dim: int, n_experts: int = 8, top_k: int = 2, hidden_dim: int | None = None, balance: str = "aux",
                 alpha: float = 0.01, bias_update: float = 0.001, score: str = "softmax", *,
                 n_shared: int = 0, z_alpha: float = 0.0, norm_topk: bool | None = None):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k harus di antara 1 dan n_experts ({n_experts}), bukan {top_k}")
        if balance not in ("none", "aux", "bias"):
            raise ValueError("balance harus 'none', 'aux', atau 'bias'")
        if score not in ("softmax", "sigmoid", "sqrtsoftplus"):
            raise ValueError("score harus 'softmax', 'sigmoid', atau 'sqrtsoftplus'")
        if hidden_dim is None:
            # Lebar SwiGLU dense (8d/3, kelipatan 4; aturan M12) dibagi k: compute aktif ≈ satu FFN dense (gagasan fine-grained)
            dense = 4 * ((int(8 * dim / 3) + 3) // 4)
            hidden_dim = max(4, 4 * ((dense // top_k + 3) // 4))
        self.dim, self.n_experts, self.top_k, self.hidden_dim = dim, n_experts, top_k, hidden_dim
        self.balance, self.alpha, self.bias_update, self.score = balance, alpha, bias_update, score
        self.z_alpha, self.n_shared = z_alpha, n_shared
        # Top-1 tanpa normalisasi (gaya Switch): bila dinormalisasi, g = 1 selalu dan router tidak menerima gradien
        self.norm_topk = (top_k > 1) if norm_topk is None else norm_topk
        self.router = nn.Linear(dim, n_experts, bias=False)                       # W_r: E × d parameter
        self.w_gate_up = nn.Parameter(torch.empty(n_experts, dim, 2 * hidden_dim))  # E·d·2f
        self.w_down = nn.Parameter(torch.empty(n_experts, hidden_dim, dim))         # E·f·d  → total 3·d·f per expert
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.normal_(self.w_gate_up, std=dim ** -0.5)
        nn.init.normal_(self.w_down, std=hidden_dim ** -0.5)
        # Shared expert: n_shared expert identik = satu SwiGLU selebar n_shared·f (jumlah parameter sama)
        self.shared = SwiGLU(dim, hidden_dim * n_shared) if n_shared else None
        self.register_buffer("sel_bias", torch.zeros(n_experts))                   # bias pemilihan (bukan parameter)
        self._last: dict = {}

    # ------------------------------------------------------------------ inti
    def _scores(self, logits: torch.Tensor) -> torch.Tensor:
        if self.score == "softmax":
            return logits.softmax(dim=-1)                 # skor saling bersaing (jumlah 1)
        if self.score == "sigmoid":
            return logits.sigmoid()                       # skor tiap expert berdiri sendiri (DeepSeek-V3, Kimi)
        return F.softplus(logits).sqrt()                  # sqrtsoftplus (DeepSeek-V4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xf = x.reshape(-1, self.dim)                                   # (N, d), N = B·T token
        logits = self.router(xf.float() if xf.dtype != torch.float32 else xf)   # router dihitung dalam float32
        s = self._scores(logits)                                       # (N, E)
        sel = s + self.sel_bias if self.balance == "bias" else s       # bias hanya untuk memilih
        idx = sel.topk(self.top_k, dim=-1).indices                     # (N, k)
        w = s.gather(1, idx)                                           # bobot dari skor ASLI
        if self.norm_topk:
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        y = torch.zeros_like(xf)
        for e in range(self.n_experts):                                # dispatch: hanya token yang memilih e
            tok, slot = torch.where(idx == e)
            if tok.numel() == 0:
                continue                                               # expert tidak dipilih siapa pun: tidak dihitung
            gu = xf[tok] @ self.w_gate_up[e]                           # (n_e, 2f)
            gate, up = gu.chunk(2, dim=-1)
            h = (F.silu(gate) * up) @ self.w_down[e]                   # (n_e, d)
            y.index_add_(0, tok, h * w[tok, slot].unsqueeze(-1).to(h.dtype))   # combine: jumlah berbobot
        if self.shared is not None:
            y = y + self.shared(xf)                                    # shared expert: selalu aktif, tanpa bobot router
        counts = F.one_hot(idx, self.n_experts).sum((0, 1)).float()    # penugasan per expert (Σ = N·k)
        self._last = dict(logits=logits, scores=s, idx=idx, counts=counts.detach(), n_tokens=xf.shape[0])
        return y.reshape(shape)

    # ------------------------------------------------------------------ penyeimbang
    def aux_loss(self) -> torch.Tensor:
        """α·E·Σ f_i·P_i (+ z_alpha · z-loss). Panggil sesudah forward; 0 bila balance != 'aux' dan z_alpha = 0."""
        if not self._last:
            raise RuntimeError("panggil forward dulu")
        L = self._last
        loss = L["logits"].new_zeros(())
        if self.balance == "aux":
            f = L["counts"] / (L["n_tokens"] * self.top_k)             # porsi penugasan, tanpa gradien, Σf = 1
            s = L["scores"]
            P = (s / s.sum(-1, keepdim=True)).mean(0)                  # porsi skor ternormalisasi, bergradien
            loss = loss + self.alpha * self.n_experts * (f * P).sum()
        if self.z_alpha:
            loss = loss + self.z_alpha * torch.logsumexp(L["logits"], dim=-1).pow(2).mean()   # router z-loss (ST-MoE)
        return loss

    @torch.no_grad()
    def update_bias(self) -> None:
        """b_i ← b_i + u·sign(c̄ − c_i) dari batch terakhir. Panggil SESUDAH optimizer.step(); hanya untuk balance='bias'."""
        if self.balance != "bias" or not self._last:
            return
        c = self._last["counts"]
        self.sel_bias += self.bias_update * torch.sign(c.mean() - c)

    def load_stats(self) -> dict:
        """{'load': porsi penugasan per expert (Σ = 1), 'maxvio': (max − rata-rata)/rata-rata, 'dead': expert < 2%, 'counts'}"""
        if not self._last:
            raise RuntimeError("panggil forward dulu")
        c = self._last["counts"]
        load = c / c.sum()
        mean = 1.0 / self.n_experts
        return {"load": load, "maxvio": float((load.max() - mean) / mean), "dead": int((load < 0.02).sum()), "counts": c}

    def n_params(self) -> dict:
        """Parameter total vs aktif per token: E·3df + router d·E (+ shared) vs k·3df + router (+ shared)."""
        expert = 3 * self.dim * self.hidden_dim
        shared = sum(p.numel() for p in self.shared.parameters()) if self.shared is not None else 0
        router = self.dim * self.n_experts
        return {"total": self.n_experts * expert + shared + router, "aktif": self.top_k * expert + shared + router}


# ---------------------------------------------------------------------- smoke test
def _data(n: int, d: int, g: torch.Generator, C: int = 8, mu=None, Wt=None):
    """Data klaster mainan (resep lab M19): 8 pusat N(0, 2²), target = peta linear acak per klaster."""
    if mu is None:
        mu = torch.randn(C, d, generator=g) * 2.0
        Wt = torch.randn(C, d, d, generator=g) / math.sqrt(d)
    c = torch.randint(0, C, (n,), generator=g)
    x = mu[c] + 0.3 * torch.randn(n, d, generator=g)
    y = torch.einsum("nij,nj->ni", Wt[c], x)
    return x, y, mu, Wt


def _smoke(seconds: float = 45.0) -> list[dict]:
    """Latih MoE mainan (d 32, E 8, top-2) beberapa ratus langkah pada tiga mode; ≤ 60 detik CPU. Bukan training sungguhan."""
    import time
    torch.set_num_threads(4)
    out, t_all = [], time.time()
    budget = seconds / 3
    for mode in ("none", "aux", "bias"):
        torch.manual_seed(0)                                           # seed sebelum membuat model
        g = torch.Generator().manual_seed(1)
        moe = MoE(dim=32, n_experts=8, top_k=2, hidden_dim=32, balance=mode, alpha=0.05, bias_update=0.01, score="sigmoid" if mode == "bias" else "softmax")
        with torch.no_grad():
            moe.router.weight.normal_(0, 0.01)                         # router mulai hampir seragam
        opt = torch.optim.Adam(moe.parameters(), lr=3e-3)
        _, _, mu, Wt = _data(1, 32, g)
        x0, y0, _, _ = _data(512, 32, g, mu=mu, Wt=Wt)
        with torch.no_grad():
            loss0 = F.mse_loss(moe(x0), y0).item()
        t0, step = time.time(), 0
        while time.time() - t0 < budget and step < 600:
            x, y, _, _ = _data(256, 32, g, mu=mu, Wt=Wt)
            loss = F.mse_loss(moe(x), y) + moe.aux_loss()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); moe.update_bias()
            step += 1
        with torch.no_grad():
            loss1 = F.mse_loss(moe(x0), y0).item()
            st = moe.load_stats()
        out.append(dict(mode=mode, steps=step, loss0=loss0, loss1=loss1, load=[round(v, 3) for v in st["load"].tolist()],
                        maxvio=round(st["maxvio"], 3), dead=st["dead"], bias=[round(v, 3) for v in moe.sel_bias.tolist()]))
    out.append(dict(detik=round(time.time() - t_all, 1)))
    return out


if __name__ == "__main__":
    for r in _smoke():
        print(r)
