r"""Memori training: rumus vs pengukuran pada GPT mini (M16 · s-memori).

Tiga pengukuran, semuanya di CPU dalam float32:
  1) aktivasi yang disimpan autograd untuk backward, per lapis, dibanding rumus 64·sbh + 4·a·s²·b
     (versi fp32 tanpa dropout dari rumus Korthikanti dkk. 2022), untuk attention eksplisit dan SDPA;
  2) gradient checkpointing: byte tersimpan, waktu per langkah, loss dan norma gradien;
  3) byte state optimizer per parameter: AdamW, SGD-momentum, Muon (+ AdamW untuk sisanya), Adafactor.

Tingkat verifikasi: [dijalankan] — forward/backward satu batch acak, tanpa training; ±20–40 detik, < 1 GB RAM.
Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\memori_training.py
"""
import json
import math
import os
import sys
import time
from dataclasses import dataclass

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)


@dataclass
class Cfg:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 256
    attn: str = "manual"            # "manual": matriks s×s disimpan · "sdpa": kernel fused (gaya FlashAttention)


class Block(nn.Module):
    """Blok GPT-2 pre-LN, GELU, tanpa dropout (supaya cocok dengan versi rumus tanpa dropout)."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.ln1, self.ln2 = nn.LayerNorm(c.n_embd), nn.LayerNorm(c.n_embd)
        self.qkv, self.proj = nn.Linear(c.n_embd, 3 * c.n_embd), nn.Linear(c.n_embd, c.n_embd)
        self.fc, self.fc2 = nn.Linear(c.n_embd, 4 * c.n_embd), nn.Linear(4 * c.n_embd, c.n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(c.block_size, c.block_size, dtype=torch.bool)), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        H = self.c.n_head
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, H, C // H).transpose(1, 2) for t in (q, k, v)]
        if self.c.attn == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(C // H))
            att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)   # (B, H, T, T) disimpan
            y = att @ v
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.fc2(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, c: Cfg, ckpt: bool = False):
        super().__init__()
        self.c, self.ckpt = c, ckpt
        self.wte, self.wpe = nn.Embedding(c.vocab_size, c.n_embd), nn.Embedding(c.block_size, c.n_embd)
        self.h = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.lnf = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.wte.weight                                  # weight tying
        for m in self.modules():                                            # init gaya GPT-2: N(0; 0,02)
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1]))
        for b in self.h:                                                    # checkpoint: simpan input blok saja
            x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False) if self.ckpt else b(x)
        logits = self.head(self.lnf(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def saved_bytes(model, idx, tgt):
    """Byte unik yang disimpan autograd untuk backward. Tensor yang storage-nya milik parameter atau buffer
    (bobot yang dirujuk Linear, mask kausal) dihitung terpisah: itu rujukan, bukan memori baru."""
    milik = {t.untyped_storage().data_ptr() for t in list(model.parameters()) + list(model.buffers())}
    baru, rujuk = {}, {}

    def pack(t):                                          # dipanggil untuk setiap tensor yang disimpan untuk backward
        st = t.untyped_storage()
        (rujuk if st.data_ptr() in milik else baru)[st.data_ptr()] = st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        _, loss = model(idx, tgt)
    return sum(baru.values()), sum(rujuk.values()), loss


def bagian_1_aktivasi(out):
    print("== 1) aktivasi per lapis: ukur vs rumus fp32 tanpa dropout 64·sbh + 4·a·s²·b (byte)")
    rows = []
    for attn in ("manual", "sdpa"):
        for (L, d, H, T, B) in [(4, 256, 8, 128, 4), (4, 256, 8, 256, 4), (4, 256, 8, 256, 8), (4, 512, 8, 256, 4)]:
            torch.manual_seed(0)
            idx = torch.randint(0, 512, (B, T))
            tot, _, _ = saved_bytes(GPT(Cfg(512, T, L, H, d, attn)), idx, idx)
            tot0, _, _ = saved_bytes(GPT(Cfg(512, T, 0, H, d, attn)), idx, idx)   # tanpa blok: embedding + head
            per = (tot - tot0) / L
            sbh = T * B * d
            rumus = 64 * sbh + 4 * H * T * T * B
            rows.append(dict(attn=attn, L=L, d=d, H=H, T=T, B=B, per_lapis=per, rumus=rumus, sbh=sbh))
            print(f"  {attn:6s} L{L} d{d} H{H} s{T} b{B}: per lapis {per:>12,.0f} B | rumus {rumus:>12,d} B | "
                  f"selisih {100 * (per / rumus - 1):+.2f}% | per sbh {per / sbh:6.2f}")
    out["aktivasi"] = rows


def bagian_2_checkpoint(out):
    print("\n== 2) gradient checkpointing (L 4, d 256, s 256, b 4, attention eksplisit)")
    c = Cfg(512, 256, 4, 8, 256, "manual")
    torch.manual_seed(0)
    idx = torch.randint(0, 512, (4, 256))
    res = {}
    for ck in (False, True):
        torch.manual_seed(0)
        m = GPT(c, ckpt=ck)
        tot, _, loss = saved_bytes(m, idx, idx)
        ts = []
        for _ in range(4):                                # langkah pertama = pemanasan, tidak dihitung
            t0 = time.perf_counter()
            m.zero_grad(set_to_none=True)
            _, l = m(idx, idx)
            l.backward()
            ts.append(time.perf_counter() - t0)
        gn = torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters())).item()
        res[str(ck)] = dict(saved_bytes=tot, loss=loss.item(), detik_per_langkah=sum(ts[1:]) / 3, norma_gradien=gn)
        print(f"  checkpoint={ck!s:5s}: tersimpan {tot:>12,d} B | {sum(ts[1:]) / 3:.3f} s/langkah | "
              f"loss {loss.item():.4f} (ln 512 = {math.log(512):.4f}) | norma gradien {gn:.6f}")
    r = res["True"]["detik_per_langkah"] / res["False"]["detik_per_langkah"]
    print(f"  memori tersimpan ÷ {res['False']['saved_bytes'] / res['True']['saved_bytes']:.1f}; waktu × {r:.2f}")
    out["checkpoint"] = res


def state_bytes(opt):
    return sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))


def bagian_3_optimizer(out):
    print("\n== 3) byte state optimizer per parameter (sesudah satu langkah; fp32)")
    rows = {}
    for nama in ("AdamW", "SGD-momentum", "Muon+AdamW", "Adafactor"):
        torch.manual_seed(0)
        m = GPT(Cfg(512, 64, 2, 4, 128))
        N = sum(p.numel() for p in m.parameters())
        if nama == "AdamW":
            opts = [torch.optim.AdamW(m.parameters(), lr=1e-3)]
        elif nama == "SGD-momentum":
            opts = [torch.optim.SGD(m.parameters(), lr=1e-2, momentum=0.9)]
        elif nama == "Adafactor":
            opts = [torch.optim.Adafactor(m.parameters(), lr=1e-2)]
        else:                                             # Muon hanya untuk matriks tersembunyi 2D
            mat = [p for n, p in m.named_parameters() if p.dim() == 2 and not n.startswith(("wte", "wpe"))]
            sisa = [p for n, p in m.named_parameters() if not (p.dim() == 2 and not n.startswith(("wte", "wpe")))]
            opts = [torch.optim.Muon(mat, lr=0.02), torch.optim.AdamW(sisa, lr=1e-3)]
        idx = torch.randint(0, 512, (2, 64))
        _, l = m(idx, idx)
        l.backward()
        for o in opts:
            o.step()
        sb = sum(state_bytes(o) for o in opts)
        rows[nama] = dict(N=N, state=sb, per_param=sb / N, total_per_param=(8 * N + sb) / N)
        print(f"  {nama:13s} N={N:,d}: state {sb:>10,d} B = {sb / N:.4f} B/param | bobot + gradien + state = "
              f"{(8 * N + sb) / N:.3f} B/param")
    out["optimizer"] = rows


if __name__ == "__main__":
    print("torch", torch.__version__)
    hasil = {}
    t0 = time.time()
    bagian_1_aktivasi(hasil)
    bagian_2_checkpoint(hasil)
    bagian_3_optimizer(hasil)
    os.makedirs(os.path.join(os.path.dirname(__file__), "out"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "out", "memori_training.json"), "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=1)
    print(f"\nselesai dalam {time.time() - t0:.1f} s")
