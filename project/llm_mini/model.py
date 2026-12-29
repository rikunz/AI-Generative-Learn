r"""GPT dari nol: satu kelas, dua preset (gpt2 | llama).

Pemilik: M13 GPT dari nol (modules/m13-gpt-dari-nol/) · rancangan: research/R13-gpt-dari-nol.md §2.2, §4.1, §11;
keputusan antarmuka FOUNDATION-SPEC §3.4. Antarmuka publik berasal dari stub orchestrator (Fase 0B, 24 Des 2026);
isi ditulis builder M13 (25 Des 2026). Nama dan signature publik tidak diubah karena dipakai: M16, M22 (sft),
M23 (lora), M24 (dpo, grpo), M26 (generate), M38 (quantize), M39 (serve), M41 (hooks), M42 (sae), M46.

Tingkat verifikasi:
  [dijalankan] jumlah parameter keempat konfigurasi; paritas logit dengan GPT2LMHeadModel (code/muat_gpt2.py) dan
               dengan inferensi numpy semantik run.c untuk stories260K (code/stories260k_torch.py).
  [smoke]      tests/test_smoke_pretrain.py (loss awal ≈ ln V, loss turun, KV cache identik), < 60 detik CPU.
Dependensi inti hanya torch dan numpy. huggingface_hub dan safetensors diimpor di dalam from_hf_gpt2 saja.

Konvensi:
  - GPT.forward(idx, targets=None, cache=None) → (logits (B, T, V), loss | None); cross_entropy ignore_index=-100.
  - Penamaan modul nanoGPT: transformer.wte, transformer.wpe (gpt2), transformer.h[i], transformer.ln_f, lm_head.
  - Komponen diimpor dari pemiliknya: Block dan RMSNorm (blocks.py, M12), yang memakai CausalSelfAttention
    (attention.py, M10: MHA/GQA + RoPE + KV cache), dan build_rope_cache (rope.py, M11, pasangan bertetangga llama2.c).
  - Preset kursus: CONFIGS['mini'] = V 88, T 32, L 2, H 2, d 32 → 29.312 parameter;
    CONFIGS['smoke'] = d 16, T 16 → 8.256; CONFIGS['stories260k'] → 260.032; CONFIGS['gpt2-small'] → 124.439.808.

Contoh:
    >>> from llm_mini.model import GPT, CONFIGS
    >>> m = GPT(CONFIGS["mini"]); m.num_params()
    29312
    >>> logits, loss = m(idx, targets)          # idx, targets: (B, T) long
"""
from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Block, RMSNorm             # M12: blok pre-norm (ln_1, attn, ln_2, mlp) dan RMSNorm
from .rope import build_rope_cache             # M11: tabel cos/sin, pasangan bertetangga (llama2.c)


@dataclass
class GPTConfig:
    vocab_size: int = 88
    block_size: int = 32
    n_layer: int = 2
    n_head: int = 2
    n_kv_head: int | None = None      # None → n_head (MHA); lebih kecil → GQA
    n_embd: int = 32
    d_ff: int | None = None           # None: gpt2 → 4d; llama → int(2·4d/3) dibulatkan ke kelipatan 4
    style: str = "gpt2"               # "gpt2" | "llama"
    bias: bool = True
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_weights: bool = True

    def __post_init__(self):
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.d_ff is None:
            h = int(2 * 4 * self.n_embd / 3)
            self.d_ff = 4 * self.n_embd if self.style == "gpt2" else 4 * ((h + 3) // 4)


CONFIGS = {
    "mini": GPTConfig(vocab_size=88, block_size=32, n_layer=2, n_head=2, n_embd=32),
    "smoke": GPTConfig(vocab_size=88, block_size=16, n_layer=2, n_head=2, n_embd=16),
    # dua preset untuk memuat checkpoint publik (R13 §3.1–§3.2)
    "stories260k": GPTConfig(vocab_size=512, block_size=512, n_layer=5, n_head=8, n_kv_head=4, n_embd=64, d_ff=172,
                             style="llama", bias=False),
    "gpt2-small": GPTConfig(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768, style="gpt2"),
}


def _norm(config: GPTConfig) -> nn.Module:
    """Normalisasi akhir ln_f: LayerNorm (gpt2, dengan bias bila config.bias) atau RMSNorm (llama, milik M12)."""
    if config.style == "gpt2":
        return nn.LayerNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
    return RMSNorm(config.n_embd, eps=config.norm_eps)


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd harus habis dibagi n_head"
        assert config.n_head % config.n_kv_head == 0, "n_head harus kelipatan n_kv_head (GQA)"
        self.config = config
        mods = dict(wte=nn.Embedding(config.vocab_size, config.n_embd))              # token → vektor
        if config.style == "gpt2":
            mods["wpe"] = nn.Embedding(config.block_size, config.n_embd)            # posisi terlatih
        mods["drop"] = nn.Dropout(config.dropout)
        mods["h"] = nn.ModuleList([Block(config) for _ in range(config.n_layer)])     # attention M10 di dalamnya
        mods["ln_f"] = _norm(config)                                                 # norm akhir
        self.transformer = nn.ModuleDict(mods)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)       # unembedding
        if config.tie_weights:
            self.transformer.wte.weight = self.lm_head.weight                        # weight tying
        if config.style == "llama":                                                  # RoPE: tabel cos/sin
            cos, sin = build_rope_cache(config.block_size, config.n_embd // config.n_head, base=config.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)                                               # N(0; 0,02), bias nol
        for pn, p in self.named_parameters():                                        # scaled residual init
            if pn.endswith("c_proj.weight") or pn.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, cache: dict | None = None):
        """idx (B, T) → (logits (B, T, V), loss | None). loss = F.cross_entropy(…, ignore_index=-100).
        cache: dict dari new_cache(); {"pos": int, …} untuk generasi bertahap dengan KV cache."""
        B, T = idx.shape
        start = cache["pos"] if cache is not None else 0
        if start + T > self.config.block_size:
            raise ValueError(f"konteks {start + T} melebihi block_size {self.config.block_size}")
        x = self.transformer.wte(idx)                                                # (B, T, d)
        if self.config.style == "gpt2":
            x = x + self.transformer.wpe(torch.arange(start, start + T, device=idx.device))
        x = self.transformer.drop(x)
        rope = None
        if self.config.style == "llama":                                             # posisi start … start+T−1
            rope = (self.rope_cos[start:start + T], self.rope_sin[start:start + T])
        for i, block in enumerate(self.transformer.h):
            x = block(x, rope=rope, cache=None if cache is None else cache["layers"][i], start_pos=start)
        logits = self.lm_head(self.transformer.ln_f(x))                              # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        if cache is not None:
            cache["pos"] = start + T
        return logits, loss

    def new_cache(self, batch_size: int = 1) -> dict:
        """KV cache kosong: per layer (k_buf, v_buf) berbentuk (B, n_kv_head, block_size, d_head), diisi attention."""
        c = self.config
        p = self.lm_head.weight
        shape = (batch_size, c.n_kv_head, c.block_size, c.n_embd // c.n_head)
        return {"pos": 0, "layers": [(torch.zeros(shape, dtype=p.dtype, device=p.device),
                                      torch.zeros(shape, dtype=p.dtype, device=p.device)) for _ in range(c.n_layer)]}

    def num_params(self, non_embedding: bool = False) -> int:
        """Parameter unik (tensor berbagi dihitung sekali). non_embedding=True mengurangi wpe, seperti
        get_num_params() nanoGPT (wte tetap dihitung karena berbagi bobot dengan lm_head)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and "wpe" in self.transformer:
            n -= self.transformer.wpe.weight.numel()
        return n

    def configure_optimizers(self, weight_decay: float, learning_rate: float, betas: tuple[float, float] = (0.9, 0.95)):
        """AdamW; weight decay hanya untuk tensor ≥ 2 dimensi."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]          # bobot Linear + embedding
        no_decay = [p for p in params if p.dim() < 2]        # bias + gain norm
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        fused = self.lm_head.weight.device.type == "cuda"    # kernel fused hanya di CUDA
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=fused)

    @classmethod
    def from_llama2c(cls, path: str) -> "GPT":
        """Muat berkas .bin llama2.c (mis. stories260K) ke preset llama; logit cocok dengan run.c.
        Berkas .pt (checkpoint train.py llama2.c) juga diterima: awalan _orig_mod. dibuang, output.weight diabaikan."""
        path = str(path)
        if path.endswith(".pt"):
            ck = torch.load(path, map_location="cpu")        # default weights_only=True: dict + tensor lolos
            a = ck["model_args"]
            hidden = int(2 * 4 * a["dim"] / 3)
            mult = a.get("multiple_of", 4)
            config = GPTConfig(vocab_size=a["vocab_size"], block_size=a["max_seq_len"], n_layer=a["n_layers"],
                               n_head=a["n_heads"], n_kv_head=a["n_kv_heads"], n_embd=a["dim"],
                               d_ff=mult * ((hidden + mult - 1) // mult), style="llama", bias=False)
            model = cls(config)
            model._muat_laporan = load_llama2c_state(model, ck["model"])
            return model.eval()
        return _from_llama2c_bin(cls, path)

    @classmethod
    def from_hf_gpt2(cls, model_id: str = "openai-community/gpt2") -> "GPT":
        """Muat bobot GPT-2 Hugging Face (vocab_size 50257, bukan 50304) ke preset gpt2."""
        from safetensors.torch import load_file             # bukan dependensi inti: hanya untuk pemuat ini
        if os.path.isfile(model_id):
            st = model_id
        elif os.path.isdir(model_id):
            st = os.path.join(model_id, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download
            st = hf_hub_download(model_id, "model.safetensors")
        model = cls(dataclasses.replace(CONFIGS["gpt2-small"]))
        model._muat_laporan = load_hf_gpt2_state(model, load_file(st))
        return model.eval()


# ---------------------------------------------------------------------------------------------------------------
# Pemuat bobot (R13 §2.13–§2.14). Bobot hanyalah kamus nama → tensor: cocokkan nama dan bentuk, lalu salin.
# ---------------------------------------------------------------------------------------------------------------
GPT2_TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


@torch.no_grad()
def load_hf_gpt2_state(model: GPT, hf_sd: dict) -> dict:
    """hf_sd: isi model.safetensors openai-community/gpt2 (kunci tanpa awalan 'transformer.').
    Conv1D HF menyimpan bobot (in, out) → ditranspos ke nn.Linear (out, in); 12 buffer h.N.attn.bias dilewati."""
    sd = model.state_dict()
    rep = {"disalin": 0, "ditranspos": 0, "dilewati": []}
    for k, v in hf_sd.items():
        if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
            rep["dilewati"].append(k)                                       # buffer causal mask (1, 1, 1024, 1024)
            continue
        kk = k if k.startswith(("transformer.", "lm_head")) else "transformer." + k
        if kk.endswith(GPT2_TRANSPOSED):
            assert v.shape[::-1] == sd[kk].shape, (kk, tuple(v.shape), tuple(sd[kk].shape))
            sd[kk].copy_(v.t())
            rep["ditranspos"] += 1
        else:
            assert v.shape == sd[kk].shape, (kk, tuple(v.shape), tuple(sd[kk].shape))
            sd[kk].copy_(v)
        rep["disalin"] += 1
    return rep


@torch.no_grad()
def load_llama2c_state(model: GPT, ck_sd: dict) -> dict:
    """ck_sd: ckpt['model'] dari stories260K.pt (model.py llama2.c, disimpan dari modul hasil torch.compile)."""
    sd0 = {k.removeprefix("_orig_mod."): v for k, v in ck_sd.items()}        # awalan dari torch.compile
    sd = model.state_dict()
    sd["transformer.wte.weight"].copy_(sd0["tok_embeddings.weight"])           # = lm_head.weight (tying)
    for i in range(model.config.n_layer):
        p, q = f"layers.{i}.", f"transformer.h.{i}."
        sd[q + "attn.c_attn.weight"].copy_(torch.cat([sd0[p + "attention.wq.weight"], sd0[p + "attention.wk.weight"],
                                                      sd0[p + "attention.wv.weight"]], dim=0))   # q | k | v
        sd[q + "attn.c_proj.weight"].copy_(sd0[p + "attention.wo.weight"])
        for w in ("w1", "w2", "w3"):
            sd[q + f"mlp.{w}.weight"].copy_(sd0[p + f"feed_forward.{w}.weight"])
        sd[q + "ln_1.weight"].copy_(sd0[p + "attention_norm.weight"])
        sd[q + "ln_2.weight"].copy_(sd0[p + "ffn_norm.weight"])
    sd["transformer.ln_f.weight"].copy_(sd0["norm.weight"])
    out = sd0.get("output.weight")
    return {"awalan_orig_mod": any(k.startswith("_orig_mod.") for k in ck_sd),
            "output_sama_dengan_embedding": bool(out is not None and torch.equal(out, sd0["tok_embeddings.weight"])),
            "angka_tersimpan": int(sum(v.numel() for v in ck_sd.values()))}


def _from_llama2c_bin(cls, path: str) -> GPT:
    """Format biner llama2.c lama: header 7 × int32, lalu float32 berurutan (run.c memakai urutan yang sama)."""
    raw = open(path, "rb").read()
    dim, hidden, L, H, KV, V, T = (int(v) for v in np.frombuffer(raw[:28], dtype=np.int32))
    shared, V = V > 0, abs(V)
    f = torch.from_numpy(np.frombuffer(raw[28:], dtype=np.float32).copy())
    o = 0

    def take(*shape):
        nonlocal o
        n = int(np.prod(shape))
        t = f[o:o + n].view(*shape)
        o += n
        return t

    hd, kvd = dim // H, dim * KV // H
    model = cls(GPTConfig(vocab_size=V, block_size=T, n_layer=L, n_head=H, n_kv_head=KV, n_embd=dim, d_ff=hidden,
                          style="llama", bias=False, tie_weights=shared))
    tok = take(V, dim)
    rms_att, wq, wk, wv = take(L, dim), take(L, dim, dim), take(L, kvd, dim), take(L, kvd, dim)
    wo, rms_ffn = take(L, dim, dim), take(L, dim)
    w1, w2, w3 = take(L, hidden, dim), take(L, dim, hidden), take(L, hidden, dim)
    rms_final = take(dim)
    take(T, hd // 2), take(T, hd // 2)                     # freq_cis lama: tidak dipakai, RoPE dihitung ulang
    sd = model.state_dict()
    with torch.no_grad():
        sd["transformer.wte.weight"].copy_(tok)
        for i in range(L):
            q = f"transformer.h.{i}."
            sd[q + "attn.c_attn.weight"].copy_(torch.cat([wq[i], wk[i], wv[i]], dim=0))
            sd[q + "attn.c_proj.weight"].copy_(wo[i])
            sd[q + "mlp.w1.weight"].copy_(w1[i]); sd[q + "mlp.w2.weight"].copy_(w2[i]); sd[q + "mlp.w3.weight"].copy_(w3[i])
            sd[q + "ln_1.weight"].copy_(rms_att[i]); sd[q + "ln_2.weight"].copy_(rms_ffn[i])
        sd["transformer.ln_f.weight"].copy_(rms_final)
        if not shared:
            sd["lm_head.weight"].copy_(take(V, dim))
    model._muat_laporan = {"format": "llama2c-bin", "header": [dim, hidden, L, H, KV, V, T], "berbagi": shared}
    return model.eval()
