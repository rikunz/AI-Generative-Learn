r"""Sparse autoencoder (SAE) untuk aktivasi GPT kursus.

Pemilik: M42 Interpretability II (modules/m42-interp-fitur/) · rancangan: research/R42-interp-fitur.md §2.3, §4.3, §11.
Antarmuka publik stub orchestrator (Fase 0B, 24 Des 2026) dipertahankan — SAE(d_model, d_sae, l1), encode, decode,
forward, normalize_decoder, dead_latents — karena dipakai M46. Tambahan builder M42 (26 Des 2026): argumen kata kunci
mode/topk/seed, fungsi fvu() dan collect_activations().
Tingkat verifikasi: [smoke] project/tests/test_smoke_sae.py (< 10 dtk CPU, data sintetis) dan
modules/m42-interp-fitur/code/sae_mini.py (300 langkah pada aktivasi nyata stories260K, < 10 dtk). Tidak ada training
sungguhan (CURRICULUM §5). Dependensi inti hanya torch (+ hooks.py M41 untuk menangkap aktivasi).

Rumus (bentuk kanonis R42 §2.3; sama dengan StandardSAE di sae-lens 6.59.1):
    f     = act(W_e (x − b_d) + b_e)            act = ReLU (mode "l1") atau TopK-k lalu ReLU (mode "topk")
    x_hat = W_d f + b_d                         kolom W_d = arah fitur, dinormalkan ke norma 1 sesudah tiap langkah
    loss  = mean_b ‖x − x_hat‖² + l1 · mean_b Σ_i |f_i|      (suku L1 hanya untuk mode "l1")
Jumlah parameter = 2·d·k + d + k (mis. d = 64, k = 256 → 33.088).

Contoh:
    >>> import torch
    >>> sae = SAE(8, 32, mode="topk", topk=2)
    >>> sum(p.numel() for p in sae.parameters())
    552
    >>> x_hat, f, loss, info = sae(torch.randn(5, 8))
    >>> x_hat.shape, f.shape, int((f > 0).sum(-1).max()) <= 2
    (torch.Size([5, 8]), torch.Size([5, 32]), True)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SAE(nn.Module):
    """SAE minimal. W_e: (d_sae, d_model), W_d: (d_model, d_sae) dengan kolom norma 1, b_e: (d_sae,), b_d: (d_model,).

    d_model: lebar aktivasi yang diurai (mis. 64 untuk resid_pre stories260K).
    d_sae:   ukuran kamus k (jumlah latent), biasanya beberapa kali d_model.
    l1:      koefisien λ suku L1 (dipakai bila mode="l1").
    mode:    "l1" (ReLU + L1, Bricken dkk. 2023) atau "topk" (k latent terbesar, Gao dkk. 2024).
    topk:    jumlah latent yang boleh aktif per token pada mode "topk".
    seed:    seed inisialisasi (kolom W_d acak normal lalu dinormalkan; W_e = W_dᵀ, "inisialisasi terikat").
    """

    def __init__(self, d_model: int, d_sae: int, l1: float = 1e-3, *, mode: str = "l1", topk: int = 8, seed: int = 0):
        super().__init__()
        if mode not in ("l1", "topk"):
            raise ValueError(f"mode harus 'l1' atau 'topk', bukan {mode!r}")
        g = torch.Generator().manual_seed(seed)
        Wd = torch.randn(d_model, d_sae, generator=g)
        Wd = Wd / Wd.norm(dim=0, keepdim=True)
        self.W_d = nn.Parameter(Wd)                                  # (d, k): kolom j = arah fitur j
        self.W_e = nn.Parameter(Wd.T.clone())                        # (k, d): inisialisasi terikat W_e = W_dᵀ
        self.b_e = nn.Parameter(torch.zeros(d_sae))
        self.b_d = nn.Parameter(torch.zeros(d_model))                # pre-encoder bias = post-decoder bias
        self.l1, self.mode, self.topk = float(l1), mode, int(topk)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(…, d_model) → (…, d_sae) aktivasi latent (≥ 0). Mode topk: hanya ≤ topk latent bukan nol per baris."""
        pre = (x - self.b_d) @ self.W_e.T + self.b_e
        if self.mode == "topk":
            v, i = pre.topk(self.topk, dim=-1)
            return torch.zeros_like(pre).scatter(-1, i, torch.relu(v))   # gradien hanya ke k latent terpilih
        return torch.relu(pre)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """(…, d_sae) → (…, d_model) rekonstruksi."""
        return f @ self.W_d.T + self.b_d

    def forward(self, x: torch.Tensor):
        """Kembalikan (x_hat, f, loss, info). info: rec (MSE per token, jumlah atas d), l1, l0 (latent aktif per token)."""
        f = self.encode(x)
        x_hat = self.decode(f)
        rec = (x_hat - x).pow(2).sum(-1).mean()
        l1 = f.abs().sum(-1).mean() if self.mode == "l1" else torch.zeros((), device=x.device)
        loss = rec + self.l1 * l1
        info = {"rec": rec.item(), "l1": float(l1.detach()), "l0": float((f > 0).float().sum(-1).mean())}
        return x_hat, f, loss, info

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Normalkan kolom W_d ke norma 1. Panggil SESUDAH opt.step(); tanpa ini L1 bisa "dicurangi" (f kecil, W_d besar)."""
        self.W_d.data /= self.W_d.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def dead_latents(sae, X, batch: int = 4096):
    """Indeks latent yang tidak pernah aktif (f > 0) pada SELURUH X (N, d_model) → LongTensor 1D.
    Ukur pada ribuan token: batch kecil melebih-lebihkan jumlah latent mati."""
    fired = torch.zeros(sae.b_e.shape[0], dtype=torch.bool, device=sae.b_e.device)
    for a in range(0, X.shape[0], batch):
        fired |= (sae.encode(X[a:a + batch]) > 0).any(0)
    return torch.nonzero(~fired).flatten()


@torch.no_grad()
def fvu(sae, X) -> float:
    """Fraction of variance unexplained: Σ‖x − x_hat‖² / Σ‖x − x̄‖² (= 1 − explained variance)."""
    x_hat = sae.decode(sae.encode(X))
    return float(((x_hat - X) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())


@torch.no_grad()
def collect_activations(model, idx_batches, layer: int, drop_bos: bool = True) -> torch.Tensor:
    """Tangkap resid_pre[layer] (residual yang MASUK blok `layer`) dari GPT kursus untuk tiap batch idx (B, T) long.

    Memakai hooks.capture milik M41 (satu fakta, satu tempat). Kembalikan (N, d_model) float32 hasil penggabungan
    semua posisi; drop_bos=True membuang posisi 0 (aktivasi BOS jauh lebih besar dan mendominasi statistik).
    """
    from llm_mini import hooks

    out = []
    for idx in idx_batches:
        with hooks.capture(model, ["resid_pre"], layers=[layer]) as acts:
            model(idx)
        r = acts["resid_pre"][layer]                                 # (B, T, d)
        out.append((r[:, 1:] if drop_bos else r).reshape(-1, r.shape[-1]).float())
    return torch.cat(out)


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())
