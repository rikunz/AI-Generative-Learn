"""projector_dari_nol.py — tiga pola penghubung visi -> LLM, ditulis dari nol. [introspeksi]

Semua model dibuat di torch.device("meta"): parameter dan shape dicek tanpa bobot nyata dan tanpa komputasi.
  ProjectorMLP   : gabung m x m patch lalu MLP dua layer (pola LLaVA-1.5, Qwen3.5 merger)
  MiniResampler  : K query terlatih membaca fitur gambar lewat cross-attention -> K token tetap (pola BLIP-2/Flamingo)
  CrossAttnBlock : token teks membaca fitur gambar lewat cross-attention bergerbang tanh(alpha), alpha awal 0 (pola Flamingo)
Bagian akhir berisi resep dua tahap LLaVA sebagai kode [tidak dijalankan: kebijakan kursus, training ditulis dan dijelaskan saja];
versi mainannya diuji di code/uji_tahap_latih.py [smoke].

Pemakaian: python code/projector_dari_nol.py
"""
import glob
import os

import torch
import torch.nn as nn

torch.set_num_threads(4)


class ProjectorMLP(nn.Module):
    """Gabung m x m patch tetangga (LayerNorm dulu), lalu MLP dua layer: d_v*m*m -> d_h -> d_t."""

    def __init__(self, d_v=768, m=2, d_h=3072, d_t=1024, norm=True):
        super().__init__()
        self.m = m
        self.norm = nn.LayerNorm(d_v) if norm else nn.Identity()
        self.fc1 = nn.Linear(d_v * m * m, d_h)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_h, d_t)

    def forward(self, x, gh, gw):                     # x: (gh*gw, d_v), urutan baris-mayor
        m = self.m
        x = self.norm(x).view(gh // m, m, gw // m, m, -1)
        x = x.permute(0, 2, 1, 3, 4).reshape((gh // m) * (gw // m), -1)   # tumpuk blok m x m menjadi satu vektor
        return self.fc2(self.act(self.fc1(x)))       # ((gh/m)*(gw/m), d_t)


class MiniResampler(nn.Module):
    """K query terlatih; tiap query membaca semua patch lewat cross-attention. Keluaran selalu (K, d_t)."""

    def __init__(self, d_v=768, d_t=1024, K=64, heads=8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(K, d_t) * 0.02)
        self.kv = nn.Linear(d_v, d_t)                  # samakan dimensi fitur gambar dengan query
        self.attn = nn.MultiheadAttention(d_t, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d_t), nn.Linear(d_t, 4 * d_t), nn.GELU(), nn.Linear(4 * d_t, d_t))

    def forward(self, x):                              # x: (N_patch, d_v), N_patch bebas
        kv = self.kv(x).unsqueeze(0)
        q = self.query.unsqueeze(0)
        h = q + self.attn(q, kv, kv, need_weights=False)[0]
        return (h + self.ffn(h))[0]                    # (K, d_t)


class CrossAttnBlock(nn.Module):
    """Disisipkan di antara layer LLM beku: token teks membaca fitur gambar; gerbang tanh(alpha) mulai dari 0."""

    def __init__(self, d_t=1024, d_v=768, heads=8):
        super().__init__()
        self.ln = nn.LayerNorm(d_t)
        self.kv = nn.Linear(d_v, d_t)
        self.attn = nn.MultiheadAttention(d_t, heads, batch_first=True)
        self.alpha = nn.Parameter(torch.zeros(1))      # tanh(0) = 0: di awal blok ini tidak mengubah LLM sama sekali

    def forward(self, h, img):                         # h: (1, T, d_t) teks; img: (1, N, d_v)
        kv = self.kv(img)
        return h + torch.tanh(self.alpha) * self.attn(self.ln(h), kv, kv, need_weights=False)[0]


def hitung_param(model):
    return sum(p.numel() for p in model.parameters())


def cek_shape():
    with torch.device("meta"):
        pm = ProjectorMLP()                                            # Qwen3.5-0.8B: 768 -> (2x2) 3.072 -> 3.072 -> 1.024
        llava = ProjectorMLP(d_v=1024, m=1, d_h=4096, d_t=4096, norm=False)   # LLaVA-1.5 7B: CLIP-L 1.024 -> Vicuna 4.096
        smol = nn.Linear(12288, 576, bias=False)                       # SmolVLM-256M: pixel shuffle 4x4 -> 12.288 -> 576
        rs = MiniResampler()
        xa = CrossAttnBlock()
        y_pm = pm(torch.empty(48 * 64, 768), 48, 64)                   # gambar 1024 x 768, patch 16 -> grid 48 x 64
        y_rs1 = rs(torch.empty(3072, 768))
        y_rs2 = rs(torch.empty(256, 768))
        y_xa = xa(torch.empty(1, 20, 1024), torch.empty(1, 3072, 768))
    print(f"ProjectorMLP (Qwen3.5-0.8B)  : {hitung_param(pm):>12,} parameter | grid 48 x 64 = 3.072 patch -> {tuple(y_pm.shape)}")
    print(f"ProjectorMLP (LLaVA-1.5 7B)  : {hitung_param(llava):>12,} parameter")
    print(f"Linear SmolVLM connector     : {hitung_param(smol):>12,} parameter")
    print(f"MiniResampler K = 64         : {hitung_param(rs):>12,} parameter | 3.072 patch -> {tuple(y_rs1.shape)}; 256 patch -> {tuple(y_rs2.shape)}")
    print(f"CrossAttnBlock               : {hitung_param(xa):>12,} parameter | teks (1, 20, 1024) + gambar 3.072 patch -> {tuple(y_xa.shape)}")


def cek_merger_resmi():
    """Bandingkan dengan merger Qwen3.5-0.8B resmi (config dari cache HF, instansiasi di meta)."""
    snap = glob.glob(os.path.join(os.environ.get("HF_HOME", ".work/cache/hf"), "hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/"))
    if not snap:
        print("config Qwen3.5-0.8B tidak ada di cache: lewati pembanding resmi")
        return
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(snap[0])
    with torch.device("meta"):
        q = AutoModelForImageTextToText.from_config(cfg)
    print(f"Qwen3.5-0.8B resmi: {type(q).__name__} | model.visual.merger {hitung_param(q.model.visual.merger):,} parameter | "
          f"vision_config hidden {cfg.vision_config.hidden_size}, spatial_merge_size {cfg.vision_config.spatial_merge_size}, out_hidden_size {cfg.vision_config.out_hidden_size}")


RESEP_DUA_TAHAP = r'''
# [tidak dijalankan: kebijakan kursus; resep LLaVA butuh GPU, encoder CLIP dan LLM 7B nyata]
# Tahap 1 — alignment: encoder dan LLM beku, hanya projector dilatih (LLaVA: 595K pasangan gambar–caption CC3M)
for p in encoder.parameters(): p.requires_grad = False
for p in llm.parameters(): p.requires_grad = False
opt = torch.optim.AdamW(projector.parameters(), lr=1e-3)
for gambar, ids, label in loader_caption:
    with torch.no_grad():
        fitur = encoder(gambar)                       # (B, N_patch, d_v)
    tok_img = projector(fitur)                        # (B, N_img, d_t): soft token gambar
    emb = torch.cat([tok_img, llm.embed(ids)], 1)     # sisipkan di posisi <image>
    loss = F.cross_entropy(llm(inputs_embeds=emb).logits[:, N_img:-1].flatten(0, 1), label[:, 1:].flatten(), ignore_index=-100)
    loss.backward(); opt.step(); opt.zero_grad()
# Tahap 2 — visual instruction tuning: encoder tetap beku, projector + LLM dilatih pada data instruksi multimodal
for p in llm.parameters(): p.requires_grad = True
opt = torch.optim.AdamW(list(projector.parameters()) + list(llm.parameters()), lr=2e-5)
# ... loop sama, label prompt diberi -100 sehingga loss hanya pada jawaban (loss mask, M22)
'''

if __name__ == "__main__":
    cek_shape()
    cek_merger_resmi()
    print(RESEP_DUA_TAHAP.strip().splitlines()[0])
