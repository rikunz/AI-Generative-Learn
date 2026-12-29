"""uji_linear_attention.py — uji project/llm_mini/linear_attention.py (milik M18).

Tingkat verifikasi: [dijalankan] uji kesetaraan (± 2 detik) + [smoke] training mainan 600 langkah (± 20 detik CPU, batas 60 detik).
Keluar dengan kode 1 bila ada uji gagal. Jalankan dari folder modul (modules/m18-attention-sejuta-token/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\uji_linear_attention.py            (semua uji)
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\uji_linear_attention.py --cepat    (tanpa smoke)

Yang diuji (research/R18 §4.4 dan §11):
 1. Bentuk rekuren = bentuk paralel gated delta rule (B 2, H 3, T 37, d_k 16, d_v 8; seed 0), float64 dan float32,
    termasuk state akhir.
 2. Paritas dengan fungsi acuan transformers 5.27.1 (torch_recurrent_gated_delta_rule dan torch_chunk_gated_delta_rule):
    state HF = transpos state kita, keluaran HF = keluaran kita / sqrt(d_k). Dilewati bila transformers tidak ada.
 3. linear_attention(): mode "plain" = ((Q Kᵀ) ⊙ M) V, mode "gated" = ((Q Kᵀ) ⊙ Γ ⊙ M) V, mode "delta" = rekuren.
 4. Contoh dua pasangan R18 §2.4 lewat linear_attention(mode="delta"): ambil kembali v1 = [1, 2] eksak.
 5. GatedDeltaNet (konvolusi pendek + gerbang keluaran): paralel = rekuren, dan prefill paralel + decode rekuren
    dengan state = forward penuh.
 6. [smoke] TinyLM 2 layer GatedDeltaNet (d 64, 19.096 parameter) pada tugas menyalin (kosakata 16):
    loss harus turun di bawah ln 15 = 2,708 (lantai tanpa menyalin) dalam 600 langkah AdamW.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.linear_attention import GatedDeltaNet, gated_delta_parallel, gated_delta_recurrent, linear_attention  # noqa: E402

torch.set_num_threads(4)
GAGAL: list[str] = []


def cek(nama: str, nilai: float, batas: float) -> None:
    ok = nilai <= batas
    print(f"{'OK   ' if ok else 'GAGAL'} {nama}: {nilai:.3g} (batas {batas:g})")
    if not ok:
        GAGAL.append(nama)


# ---- 1. rekuren = paralel -----------------------------------------------------------------------------------------
torch.manual_seed(0)
B, H, T, dk, dv = 2, 3, 37, 16, 8
q = F.normalize(torch.randn(B, H, T, dk, dtype=torch.float64), dim=-1)
k = F.normalize(torch.randn(B, H, T, dk, dtype=torch.float64), dim=-1)
v = torch.randn(B, H, T, dv, dtype=torch.float64)
alpha = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64) + 3)        # dekat 1 (rata-rata ±0,94)
beta = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64))
o_rec, S_rec = gated_delta_recurrent(q, k, v, alpha, beta)
o_par, S_par = gated_delta_parallel(q, k, v, alpha, beta, return_state=True)
cek("float64 max|rekuren - paralel|", (o_rec - o_par).abs().max().item(), 1e-12)
cek("float64 max|state rekuren - state paralel|", (S_rec - S_par).abs().max().item(), 1e-12)
q32, k32, v32, a32, b32 = (x.float() for x in (q, k, v, alpha, beta))
o_rec32, S_rec32 = gated_delta_recurrent(q32, k32, v32, a32, b32)
o_par32 = gated_delta_parallel(q32, k32, v32, a32, b32)
cek("float32 max|rekuren - paralel|", (o_rec32 - o_par32).abs().max().item(), 1e-5)

# ---- 2. paritas dengan transformers -------------------------------------------------------------------------------
try:
    import transformers
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
except ImportError:                                                         # pragma: no cover
    print("LEWAT paritas transformers: paket tidak terpasang")
else:
    qh, kh, vh = (x.transpose(1, 2) for x in (q32, k32, v32))               # HF: (B, T, H, d)
    gh, bh = torch.log(a32).transpose(1, 2), b32.transpose(1, 2)             # g = log α (≤ 0), bukan α
    o_hf, S_hf = torch_recurrent_gated_delta_rule(qh, kh, vh, g=gh, beta=bh, output_final_state=True, use_qk_l2norm_in_kernel=False)
    o_hfc, _ = torch_chunk_gated_delta_rule(qh, kh, vh, g=gh, beta=bh, chunk_size=16, output_final_state=True, use_qk_l2norm_in_kernel=False)
    kita = o_rec32 / math.sqrt(dk)                                           # HF mengalikan q dengan d_k^(-1/2) di dalam
    print(f"      transformers {transformers.__version__}")
    cek("max|kita - HF rekuren|", (kita - o_hf.transpose(1, 2)).abs().max().item(), 1e-6)
    cek("max|kita - HF chunk(16)|", (kita - o_hfc.transpose(1, 2)).abs().max().item(), 1e-6)
    cek("max|state kita^T - state HF|", (S_rec32.transpose(-1, -2) - S_hf).abs().max().item(), 1e-5)

# ---- 3. tiga mode linear_attention --------------------------------------------------------------------------------
M = torch.tril(torch.ones(T, T, dtype=torch.float64))
o_plain = linear_attention(q, k, v, mode="plain")
cek("mode plain = ((Q K^T) * M) V", (o_plain - ((q @ k.transpose(-1, -2)) * M) @ v).abs().max().item(), 1e-12)
logg = torch.cumsum(torch.log(alpha), -1)
Gam = torch.exp((logg[..., :, None] - logg[..., None, :]).masked_fill(M == 0, float("-inf")))
o_gated = linear_attention(q, k, v, mode="gated", alpha=alpha)
cek("mode gated = ((Q K^T) * Gamma * M) V", (o_gated - ((q @ k.transpose(-1, -2)) * Gam) @ v).abs().max().item(), 1e-12)
o_delta = linear_attention(q, k, v, mode="delta", alpha=alpha, beta=beta)
cek("mode delta = gated_delta_recurrent", (o_delta - o_rec).abs().max().item(), 1e-15)

# ---- 4. contoh dua pasangan R18 §2.4 ------------------------------------------------------------------------------
k2p = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]], dtype=torch.float64)   # k1, k2, lalu k "kosong"
v2p = torch.tensor([[[[1.0, 2.0], [3.0, -1.0], [0.0, 0.0]]]], dtype=torch.float64)
q2p = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]]], dtype=torch.float64)   # langkah 3: baca dengan k1
beta2p = torch.tensor([[[1.0, 1.0, 0.0]]], dtype=torch.float64)                    # β = 0 di langkah 3: tidak menulis
o2p = linear_attention(q2p, k2p, v2p, mode="delta", beta=beta2p)
print("      dua pasangan: S2 k2 =", o2p[0, 0, 1].tolist(), "| S2 k1 =", o2p[0, 0, 2].tolist())
cek("dua pasangan: ambil k1 = [1, 2]", (o2p[0, 0, 2] - torch.tensor([1.0, 2.0], dtype=torch.float64)).abs().max().item(), 1e-15)

# ---- 5. layer GatedDeltaNet ---------------------------------------------------------------------------------------
torch.manual_seed(1)
layer = GatedDeltaNet(d_model=32, n_heads=2, d_head=16, use_conv=True, use_out_gate=True).double()
x = torch.randn(2, 20, 32, dtype=torch.float64)
with torch.no_grad():
    y_par, st_par = layer(x, mode="parallel")
    y_rec, st_rec = layer(x, mode="recurrent")
    y_pre, st_pre = layer(x[:, :12], mode="parallel")                       # prefill 12 token sekaligus
    y_dec, _ = layer(x[:, 12:], mode="recurrent", state=st_pre)             # lanjut 8 token dengan state
cek("GatedDeltaNet paralel = rekuren", (y_par - y_rec).abs().max().item(), 1e-12)
cek("GatedDeltaNet state paralel = rekuren", (st_par["S"] - st_rec["S"]).abs().max().item(), 1e-12)
cek("prefill paralel + decode rekuren = penuh", (torch.cat([y_pre, y_dec], 1) - y_par).abs().max().item(), 1e-12)
n_state = GatedDeltaNet.state_numel(64, 128)
print(f"      state satu layer, 64 head x 128 x 128: {n_state:,} angka = {n_state * 4 / 2**20:.0f} MiB fp32 (tidak bergantung T)")


# ---- 6. smoke training --------------------------------------------------------------------------------------------
class TinyLM(nn.Module):
    """Embedding → L × (pre-RMSNorm + GatedDeltaNet + residual) → kepala. Tanpa FFN: hanya mixer urutan yang diuji."""

    def __init__(self, V: int = 16, d: int = 64, L: int = 2, n_heads: int = 2, d_head: int = 16):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(GatedDeltaNet(d, n_heads, d_head) for _ in range(L))
        self.norms = nn.ModuleList(nn.RMSNorm(d) for _ in range(L))
        self.head = nn.Linear(d, V)

    def forward(self, idx, mode="parallel"):
        h = self.emb(idx)
        for norm, blk in zip(self.norms, self.blocks):
            h = h + blk(norm(h), mode)[0]
        return self.head(h)


def batch(n=64, half=8, V=16):
    """Tugas menyalin: 8 token acak dari {1..15}, lalu 8 token yang sama. Hanya paruh kedua yang dinilai."""
    a = torch.randint(1, V, (n, half))
    return torch.cat([a, a], 1)


if "--cepat" not in sys.argv:
    torch.manual_seed(0)
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"      TinyLM: {n_par:,} parameter; lantai tanpa menyalin = ln 15 = {math.log(15):.3f}")
    t0, hist = time.time(), []
    for step in range(1, 601):
        xb = batch()
        logits = model(xb[:, :-1])
        loss = F.cross_entropy(logits[:, 7:].reshape(-1, 16), xb[:, 8:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if step == 1 or step % 100 == 0:
            print(f"      langkah {step:3d}: loss {hist[-1]:.3f} (rata-rata 20 terakhir {sum(hist[-20:]) / len(hist[-20:]):.3f})  {time.time() - t0:.1f} s")
    dur = time.time() - t0
    akhir = sum(hist[-20:]) / 20
    with torch.no_grad():
        xb = batch(4)
        selisih = (model(xb, "parallel") - model(xb, "recurrent")).abs().max().item()
    cek("smoke: loss akhir (rata-rata 20) < ln 15", akhir, math.log(15))
    cek("smoke: loss akhir < loss awal", akhir - hist[0], 0.0)
    cek("smoke: durasi (detik)", dur, 60.0)
    cek("smoke: max|logit paralel - rekuren| sesudah training", selisih, 1e-4)

print("SEMUA LULUS" if not GAGAL else f"GAGAL: {GAGAL}")
sys.exit(1 if GAGAL else 0)
