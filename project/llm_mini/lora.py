r"""LoRA dari nol untuk GPT kursus.

Pemilik: M23 LoRA & fine-tuning efisien (modules/m23-peft-lora/) · rancangan: research/R23-peft-lora.md §2.3, §4.2, §11.
Antarmuka publik berasal dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M23 (25 Des 2026).
Nama dan signature publik stub tidak diubah karena dipakai: M24, M46. Fungsi tambahan (lora_parameters, count_params,
lora_state_dict, load_lora_state_dict) mengikuti rancangan R23 §11.
Tingkat verifikasi: [smoke] (tests/test_smoke_lora.py, < 10 detik CPU). Dependensi inti hanya torch dan numpy.

Rumus satu lapis (Hu dkk. 2021, §4.1):
    h = W0 x + b + s · B A x,     s = alpha / r  (atau alpha / sqrt(r) bila rslora=True; Kalajdzievski 2023)
    W0 (out × in) dan b beku; A (r × in) acak kaiming-uniform(a=√5) seperti peft; B (out × r) NOL.
Karena B = 0, suku tambahan bernilai nol eksak: keluaran awal identik bit per bit dengan base, dan pada langkah
pertama hanya B yang mendapat gradien (∂L/∂A = s·Bᵀ g xᵀ = 0).

Contoh:
    >>> from llm_mini.model import GPT, CONFIGS
    >>> from llm_mini.lora import apply_lora, count_params, merge_lora
    >>> m = apply_lora(GPT(CONFIGS["mini"]), r=4, alpha=8.0)    # in-place: bekukan semua, sisipkan LoRALinear
    >>> count_params(m)                                          # (parameter terlatih, total)
    (4096, 33408)
    >>> m = merge_lora(m)                                        # lebur BA ke W; kembali berarsitektur base
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

TARGET_DEFAULT = ("c_attn", "c_proj", "c_fc", "w1", "w2", "w3")   # nama modul GPT kursus (M10, M12, M13)


class LoRALinear(nn.Module):
    """Pembungkus nn.Linear: y = x W0ᵀ + b + s · dropout(x) Aᵀ Bᵀ. Hanya A dan B yang dilatih."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0, rslora: bool = False):
        super().__init__()
        if r < 1:
            raise ValueError("r harus ≥ 1")
        self.base, self.r, self.alpha, self.rslora = base, int(r), float(alpha), bool(rslora)
        self.scaling = self.alpha / math.sqrt(self.r) if rslora else self.alpha / self.r
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.empty(self.r, base.in_features, device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev, dtype=dt))   # B = 0 → ΔW = 0
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))          # U(±1/√in), sama dengan peft init_lora_weights=True
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False
        for p in self.base.parameters():                          # W0 dan b beku
            p.requires_grad_(False)

    def delta_weight(self) -> torch.Tensor:
        """ΔW = s · B A, bentuk (out, in) seperti base.weight."""
        return (self.B @ self.A) * self.scaling

    def forward(self, x):
        y = self.base(x)
        if self.merged:                                           # BA sudah dilebur ke W: jangan dihitung dua kali
            return y
        return y + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scaling

    @torch.no_grad()
    def merge(self):
        """W ← W0 + s·BA (in-place). Inferensi kemudian secepat base."""
        if not self.merged:
            self.base.weight += self.delta_weight()
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """W ← W − s·BA: kembali ke W0 (selisih hanya pembulatan float), misalnya untuk menukar tugas."""
        if self.merged:
            self.base.weight -= self.delta_weight()
            self.merged = False

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha:g}, scaling={self.scaling:g}, merged={self.merged}"


def apply_lora(model, targets=TARGET_DEFAULT, r: int = 8, alpha: float = 16.0,
               dropout: float = 0.0, rslora: bool = False):
    """Bekukan SEMUA parameter, lalu ganti setiap nn.Linear yang namanya ada di `targets` dengan LoRALinear.

    In-place (seperti peft.get_peft_model): salin model dengan copy.deepcopy bila base asli masih dibutuhkan.
    lm_head tidak pernah ditarget (sama dengan target_modules="all-linear" di peft). Pada GPT kursus gaya gpt2,
    nama c_proj dipakai di attention DAN di MLP, jadi keduanya ikut ditarget (4 lapis LoRA per blok).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    found = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and cname in targets and not full.endswith("lm_head"):
                setattr(mod, cname, LoRALinear(child, r, alpha, dropout, rslora))
                found += 1
    if found == 0:
        raise ValueError(f"tidak ada nn.Linear bernama {targets}; periksa nama modul dengan model.named_modules()")
    return model


def lora_parameters(model) -> list:
    """Daftar parameter yang dilatih (A dan B) untuk optimizer."""
    return [p for p in model.parameters() if p.requires_grad]


def count_params(model) -> tuple[int, int]:
    """(parameter terlatih, total). Total memuat parameter adapter, seperti penyebut 'trainable%' peft."""
    seen, tr, tot = set(), 0, 0
    for p in model.parameters():                                  # model.parameters() sudah melewati bobot terikat ganda
        if id(p) in seen:
            continue
        seen.add(id(p))
        tot += p.numel()
        tr += p.numel() if p.requires_grad else 0
    return tr, tot


@torch.no_grad()
def merge_lora(model):
    """Setara peft merge_and_unload: lebur s·BA ke W lalu kembalikan nn.Linear biasa. In-place; mengembalikan model."""
    for _, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                setattr(mod, cname, child.base)
    return model


def lora_state_dict(model) -> dict:
    """Hanya tensor A dan B (inilah 'adapter' yang disimpan; ukurannya kecil)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


def load_lora_state_dict(model, sd: dict):
    """Muat A dan B ke model yang sudah dipasangi apply_lora dengan r yang sama."""
    missing = [k for k in sd if k not in model.state_dict()]
    if missing:
        raise KeyError(f"kunci adapter tidak cocok, mis. {missing[:3]}")
    model.load_state_dict(sd, strict=False)
    return model


def spectrum_stats(W_base, W_ft, rs=(1, 2, 4, 8, 16, 32, 64, 128, 256)) -> dict:
    """Statistik spektrum ΔW = W_ft − W_base (tensor atau array 2D).

    Mengembalikan {'sigma': σ menurun (np.ndarray float64), 'energy': energi kumulatif E(r),
    'r50', 'r90', 'r99': rank terkecil dengan E ≥ 0,5/0,9/0,99, 'err': {r: sqrt(1 − E(r))}} —
    galat Frobenius relatif aproksimasi rank-r terbaik (Eckart–Young). Rumus sama dengan code/delta_bobot.py M23.
    """
    to_np = lambda w: w.detach().double().cpu().numpy() if isinstance(w, torch.Tensor) else np.asarray(w, dtype=np.float64)
    d = to_np(W_ft) - to_np(W_base)
    s = np.linalg.svd(d, compute_uv=False)
    tot = float(np.sum(s ** 2))
    if tot == 0.0:                                                # ΔW nol: tidak ada yang perlu diaproksimasi
        return {"sigma": s, "energy": np.ones_like(s), "r50": 0, "r90": 0, "r99": 0, "err": {r: 0.0 for r in rs}}
    c = np.cumsum(s ** 2) / tot
    k = lambda q: int(np.searchsorted(c, q) + 1)
    err = {r: float(np.sqrt(max(0.0, 1.0 - c[min(r, len(c)) - 1]))) for r in rs}
    return {"sigma": s, "energy": c, "r50": k(0.5), "r90": k(0.9), "r99": k(0.99), "err": err}
