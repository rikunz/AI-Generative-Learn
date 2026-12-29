r"""Smoke test project/llm_mini/blocks.py (RMSNorm, MLP, SwiGLU, Block).

Modul M12 · tingkat verifikasi: [smoke] — selesai < 60 detik di CPU; satu-satunya "training" adalah 40 langkah Adam
pada model mainan ±59 ribu parameter, hanya untuk membuktikan gradien mengalir dan loss turun (CURRICULUM §5).

Pemakaian (dari root kursus):  python modules/m12-blok-transformer/code/uji_blocks.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_mini.blocks import MLP, Block, RMSNorm, SwiGLU  # noqa: E402
from llm_mini.model import GPTConfig  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
HASIL = []


def cek(nama, ok, info=""):
    HASIL.append(ok)
    print(f"[{'LOLOS' if ok else 'GAGAL'}] {nama}{' — ' + info if info else ''}")


t0 = time.time()
n_par = lambda m: sum(p.numel() for p in m.parameters())

# (a) blok gaya Llama mempertahankan bentuk (B, T, d)
cfg_l = GPTConfig(n_embd=64, n_head=8, n_kv_head=4, d_ff=172, style="llama", bias=False)
blk = Block(cfg_l)
x = torch.randn(2, 10, 64)
y = blk(x)
cek("Block llama: bentuk (2, 10, 64) dipertahankan", tuple(y.shape) == (2, 10, 64), str(tuple(y.shape)))

# (b) parameter tanpa attention = SwiGLU 3·64·172 + dua RMSNorm 2·64
p_mlp_norm = n_par(blk.mlp) + n_par(blk.ln_1) + n_par(blk.ln_2)
cek("Block llama tanpa attention = 33.024 + 128", p_mlp_norm == 33024 + 128, f"{p_mlp_norm:,}")
cek("attention GQA 8/4 head (d 64) = 12.288 parameter (stories260K)", n_par(blk.attn) == 12288, f"{n_par(blk.attn):,}")

# (c) RMSNorm = F.rms_norm = torch.nn.RMSNorm(eps=1e-5)
w = torch.randn(64)
rn = RMSNorm(64, eps=1e-5)
with torch.no_grad():
    rn.weight.copy_(w)
ref1 = F.rms_norm(x, (64,), w, 1e-5)
ref2 = nn.RMSNorm(64, eps=1e-5)
with torch.no_grad():
    ref2.weight.copy_(w)
d1, d2 = (rn(x) - ref1).abs().max().item(), (rn(x) - ref2(x)).abs().max().item()
cek("RMSNorm = F.rms_norm dan nn.RMSNorm(eps=1e-5)", max(d1, d2) < 1e-6, f"max|selisih| {max(d1, d2):.1e}")
xb = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
out_bf = RMSNorm(4).to(torch.bfloat16)(xb)                    # model bf16: statistik tetap dihitung di float32
cek("RMSNorm bf16 → bf16, nilai ≈ [0,3651; 0,7303; 1,0954; 1,4606]", out_bf.dtype == torch.bfloat16
    and (out_bf.float() - torch.tensor([[0.365148, 0.730296, 1.095444, 1.460593]])).abs().max().item() < 1e-2,
    str([round(v, 4) for v in out_bf.float().tolist()[0]]))

# (d) aturan d_ff llama2.c
cek("SwiGLU(64).w1.weight.shape == (172, 64)", tuple(SwiGLU(64).w1.weight.shape) == (172, 64))
cek("SwiGLU(768, multiple_of=256): d_ff = 2.048 (8d/3 tepat)", SwiGLU(768, multiple_of=256).w1.out_features == 2048)
cek("SwiGLU(4096, multiple_of=256): d_ff = 11.008", SwiGLU(4096, multiple_of=256).w1.out_features == 11008)

# (e) blok GPT-2 small: 12d² + 13d
cfg_g = GPTConfig(n_embd=768, n_head=12, style="gpt2")
bg = Block(cfg_g)
cek("Block gpt2 d=768 = 12d² + 13d = 7.087.872", n_par(bg) == 7087872, f"{n_par(bg):,}")
cek("MLP(768) = 8d² + 5d = 4.722.432", n_par(MLP(768)) == 4722432)

# (f) paritas sublayer FFN dengan bobot nyata stories260K lapis 0 (resid_mid → resid_post)
from stories260k import Model260K, muat  # noqa: E402

cfgm, W, tok = muat("aset")
mod = Model260K(cfgm, W)
ids = tok.encode("Once upon a time")
_, cap = mod.run(ids)
ln2, sw = RMSNorm(64), SwiGLU(64)
with torch.no_grad():
    ln2.weight.copy_(torch.tensor(W["rms_ffn"][0]))
    sw.w1.weight.copy_(torch.tensor(W["w1"][0]))
    sw.w2.weight.copy_(torch.tensor(W["w2"][0]))
    sw.w3.weight.copy_(torch.tensor(W["w3"][0]))
    mid = cap["embed"] + cap["attn_out"][0]
    post = mid + sw(ln2(mid))
dif = (post - cap["resid_post"][0]).abs().max().item()
cek("x + SwiGLU(RMSNorm(x)) = resid_post lapis 0 stories260K", dif < 1e-5, f"max|selisih| {dif:.1e}")

# (g) stream tidak diganti: bila semua proyeksi keluaran nol, blok = identitas
with torch.no_grad():
    blk.attn.c_proj.weight.zero_()
    blk.mlp.w2.weight.zero_()
cek("proyeksi keluaran nol → Block(x) == x (jalur identitas)", torch.equal(blk(x), x))

# (h) causal: mengubah token terakhir tidak mengubah keluaran posisi sebelumnya
blk2 = Block(cfg_l)
x2 = x.clone()
x2[:, -1] += 5.0
with torch.no_grad():
    dd = (blk2(x)[:, :-1] - blk2(x2)[:, :-1]).abs().max().item()
cek("causal: posisi 0..T−2 tidak berubah saat token terakhir diubah", dd == 0.0, f"{dd}")

# (i) smoke training: 2 blok + embedding + head, tugas mainan "salin token sebelumnya"
class Mini(nn.Module):
    def __init__(self, V=32, d=48):
        super().__init__()
        c = GPTConfig(vocab_size=V, n_embd=d, n_head=4, style="gpt2", block_size=16)
        self.wte, self.wpe = nn.Embedding(V, d), nn.Embedding(16, d)
        self.h = nn.ModuleList([Block(c) for _ in range(2)])
        self.ln_f = nn.LayerNorm(d)
        nn.init.normal_(self.wte.weight, std=0.02)              # seperti initializer_range GPT-2; N(0,1) bawaan
        nn.init.normal_(self.wpe.weight, std=0.02)              # nn.Embedding membuat logit awal terlalu besar

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1]))
        for b in self.h:
            x = b(x)
        return self.ln_f(x) @ self.wte.weight.T                 # weight tying

torch.manual_seed(1)
net, V = Mini(), 32
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
data = torch.randint(0, V, (64, 16))
loss0 = None
for step in range(40):
    logits = net(data[:, :-1])
    loss = F.cross_entropy(logits[:, 1:].reshape(-1, V), data[:, :-2].reshape(-1))   # target = token sebelumnya
    if loss0 is None:
        loss0 = loss.item()
    opt.zero_grad()
    loss.backward()
    opt.step()
cek(f"loss awal ≈ ln V = {math.log(V):.3f}", abs(loss0 - math.log(V)) < 0.35, f"{loss0:.3f}")
cek("loss turun setelah 40 langkah Adam (model mainan)", loss.item() < loss0 - 0.5, f"{loss0:.3f} → {loss.item():.3f} · {n_par(net):,} parameter")

print(f"{sum(HASIL)}/{len(HASIL)} lolos · {time.time() - t0:.1f} s (satu mesin, beban paralel)")
sys.exit(0 if all(HASIL) else 1)
