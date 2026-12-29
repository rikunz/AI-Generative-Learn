r"""Satu blok Transformer pre-LN dari nol, dicocokkan dengan tiga implementasi acuan.

Modul M12 · bagian s-residual-stream / s-tiga-keluarga.
Tingkat verifikasi: [dijalankan] (< 10 detik CPU, bobot acak; tidak ada training).

Yang dibuktikan:
  1. Blok gaya GPT-2 buatan sendiri = transformers GPT2Block (bila diberi mask causal 4D).
  2. GPT2Block yang dipanggil TANPA attention_mask pada backend eager melakukan attention dua arah (jebakan).
  3. Blok yang sama = torch.nn.TransformerEncoderLayer(norm_first=True) + mask causal (decoder-only = encoder + mask).
  4. SwiGLU dan RMSNorm buatan sendiri = LlamaMLP dan LlamaRMSNorm.
  5. Jumlah parameter = 12d² + 13d.

Pemakaian (dari folder modul):  python code/blok_transformer.py
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

torch.set_num_threads(4)
torch.manual_seed(0)


class MLP(nn.Module):                                   # GPT-2: d → 4d → d
    def __init__(self, d, dff, approx="tanh"):
        super().__init__()
        self.fc, self.proj, self.approx = nn.Linear(d, dff), nn.Linear(dff, d), approx

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate=self.approx))


class Block(nn.Module):                                 # x = x + attn(ln1(x)); x = x + mlp(ln2(x))
    def __init__(self, d, h, dff, approx="tanh"):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o, self.mlp = nn.Linear(d, 3 * d), nn.Linear(d, d), MLP(d, dff, approx)

    def attn(self, x, causal=True):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2) for t in self.qkv(x).split(d, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.o(y.transpose(1, 2).reshape(B, T, d))

    def forward(self, x, causal=True):
        x = x + self.attn(self.ln1(x), causal)          # stream tidak diganti, hanya ditambahi
        return x + self.mlp(self.ln2(x))


class SwiGLU(nn.Module):                                # w2(silu(w1 x) * w3 x), tanpa bias
    def __init__(self, d, dff):
        super().__init__()
        self.w1, self.w2, self.w3 = nn.Linear(d, dff, bias=False), nn.Linear(dff, d, bias=False), nn.Linear(d, dff, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rms_norm(x, w, eps):                                # eps DI DALAM akar
    return w * (x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps))


d, h, dff, T = 64, 4, 256, 10
x = torch.randn(1, T, d)

# ---- 1–2. GPT2Block (Conv1D menyimpan bobot sebagai (in, out): transpos saat menyalin)
cfg = transformers.GPT2Config(n_embd=d, n_head=h, n_inner=dff, n_positions=32, resid_pdrop=0.0, attn_pdrop=0.0, embd_pdrop=0.0)
cfg._attn_implementation = "eager"
ref = GPT2Block(cfg, layer_idx=0).eval()
with torch.no_grad():
    for p in ref.parameters():
        p.normal_(0, 0.2)
mine = Block(d, h, dff).eval()
with torch.no_grad():
    mine.ln1.load_state_dict(ref.ln_1.state_dict()); mine.ln2.load_state_dict(ref.ln_2.state_dict())
    mine.qkv.weight.copy_(ref.attn.c_attn.weight.T); mine.qkv.bias.copy_(ref.attn.c_attn.bias)
    mine.o.weight.copy_(ref.attn.c_proj.weight.T); mine.o.bias.copy_(ref.attn.c_proj.bias)
    mine.mlp.fc.weight.copy_(ref.mlp.c_fc.weight.T); mine.mlp.fc.bias.copy_(ref.mlp.c_fc.bias)
    mine.mlp.proj.weight.copy_(ref.mlp.c_proj.weight.T); mine.mlp.proj.bias.copy_(ref.mlp.c_proj.bias)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]          # mask aditif causal (1, 1, T, T)
    a = ref(x, attention_mask=mask)
    b = mine(x)
    print("GPT2Block(+mask causal 4D) vs Block dari nol: max|diff| =", (a - b).abs().max().item())
    c = ref(x)                                                            # TANPA mask
    print("GPT2Block(tanpa attention_mask) vs Block dua arah:", (c - mine(x, causal=False)).abs().max().item(),
          "| vs Block causal:", (c - b).abs().max().item())

# ---- 3. TransformerEncoderLayer pre-LN + mask causal (GELU eksak bila activation="gelu")
enc = nn.TransformerEncoderLayer(d, h, dff, dropout=0.0, activation="gelu", norm_first=True, batch_first=True).eval()
m2 = Block(d, h, dff, approx="none").eval()
with torch.no_grad():
    m2.ln1.load_state_dict(enc.norm1.state_dict()); m2.ln2.load_state_dict(enc.norm2.state_dict())
    m2.qkv.weight.copy_(enc.self_attn.in_proj_weight); m2.qkv.bias.copy_(enc.self_attn.in_proj_bias)
    m2.o.weight.copy_(enc.self_attn.out_proj.weight); m2.o.bias.copy_(enc.self_attn.out_proj.bias)
    m2.mlp.fc.load_state_dict(enc.linear1.state_dict()); m2.mlp.proj.load_state_dict(enc.linear2.state_dict())
    causal = nn.Transformer.generate_square_subsequent_mask(T)
    e = enc(x, src_mask=causal, is_causal=True)
    print("TransformerEncoderLayer(norm_first=True, causal) vs Block dari nol: max|diff| =", (e - m2(x)).abs().max().item())

# ---- 4. SwiGLU / RMSNorm vs kelas Llama di transformers
lcfg = transformers.LlamaConfig(hidden_size=d, intermediate_size=172, hidden_act="silu", rms_norm_eps=1e-5)
lm, sw = LlamaMLP(lcfg).eval(), SwiGLU(d, 172).eval()
with torch.no_grad():
    sw.w1.weight.copy_(lm.gate_proj.weight); sw.w3.weight.copy_(lm.up_proj.weight); sw.w2.weight.copy_(lm.down_proj.weight)
    rn = LlamaRMSNorm(d, eps=1e-5)
    rn.weight.normal_()
    print("LlamaMLP vs SwiGLU dari nol:", (lm(x) - sw(x)).abs().max().item(),
          "| LlamaRMSNorm vs RMSNorm dari nol:", (rn(x) - rms_norm(x, rn.weight, 1e-5)).abs().max().item(),
          "| nn.RMSNorm(eps=1e-5) vs dari nol:", (nn.RMSNorm(d, eps=1e-5)(x) - rms_norm(x, 1.0, 1e-5)).abs().max().item())

# ---- 5. hitung parameter
n = lambda m: sum(p.numel() for p in m.parameters())
print("params mine", n(mine), "ref", n(ref), "12d^2+13d (dff=4d)", 12 * d * d + 13 * d)
