r"""Pemuat model stories260K (karpathy/tinyllamas, lisensi MIT) + forward PyTorch dengan titik tangkap dan ablasi.

Modul M12 · dipakai oleh residual_stream_stories.py dan statistik_neuron_ffn.py.
Tingkat verifikasi: [dijalankan] (lewat kedua skrip itu; paritas dengan vektor uji riset R12 §7.3).

Sumber bobot (pilih salah satu):
  * aset kursus  assets/models/stories260k.js  (berkas .bin dan tok512.bin asli dalam base64; tanpa jaringan)
  * Hugging Face karpathy/tinyllamas, berkas stories260K/stories260K.bin dan stories260K/tok512.bin (hf_hub_download)

Semantik forward mengikuti llama2.c run.c: RMSNorm (eps 1e-5, eps di dalam akar), RoPE pasangan bertetangga
(elemen 2i dan 2i+1 diputar bersama), GQA 8 head query / 4 head KV, SwiGLU w2(silu(w1 x) * w3 x), unembedding = embedding.
"""
from __future__ import annotations

import base64
import math
import re
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ASET = Path(__file__).resolve().parents[3] / "assets" / "models" / "stories260k.js"


# ------------------------------------------------------------------ membaca berkas
def _baca_aset(path: Path = ASET) -> tuple[bytes, bytes]:
    """Ambil dua berkas biner asli dari aset JS kursus (field bin dan tok berisi base64)."""
    teks = path.read_text(encoding="utf-8")
    b = re.search(r"bin:\s*'([^']+)'", teks).group(1)
    t = re.search(r"tok:\s*'([^']+)'", teks).group(1)
    return base64.b64decode(b), base64.b64decode(t)


def _baca_hf() -> tuple[bytes, bytes]:
    """Unduh (sekali, ±1,06 MB) dari repositori resmi; tersimpan di cache HF_HOME."""
    from huggingface_hub import hf_hub_download
    pb = hf_hub_download("karpathy/tinyllamas", "stories260K/stories260K.bin")
    pt = hf_hub_download("karpathy/tinyllamas", "stories260K/tok512.bin")
    return Path(pb).read_bytes(), Path(pt).read_bytes()


def muat(sumber: str = "aset"):
    """→ (cfg, W, tok). W berisi array float32 dengan bentuk llama2.c (baris = keluaran)."""
    raw, rawtok = _baca_aset() if sumber == "aset" else _baca_hf()
    dim, hidden, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    shared, V = V > 0, abs(V)                       # vocab_size positif = classifier berbagi bobot dengan embedding
    f = np.frombuffer(raw, dtype=np.float32, offset=28)
    hs, kvd = dim // H, KV * (dim // H)
    o = 0

    def ambil(*shape):
        nonlocal o
        n = int(np.prod(shape))
        a = f[o:o + n].reshape(shape).copy()
        o += n
        return a

    W = {"emb": ambil(V, dim), "rms_att": ambil(L, dim), "wq": ambil(L, dim, dim), "wk": ambil(L, kvd, dim),
         "wv": ambil(L, kvd, dim), "wo": ambil(L, dim, dim), "rms_ffn": ambil(L, dim), "w1": ambil(L, hidden, dim),
         "w2": ambil(L, dim, hidden), "w3": ambil(L, hidden, dim), "rms_final": ambil(dim)}
    ambil(T, hs // 2), ambil(T, hs // 2)            # tabel freq_cis lama: tidak dipakai (RoPE dihitung ulang)
    W["cls"] = W["emb"] if shared else ambil(V, dim)
    cfg = dict(dim=dim, hidden=hidden, L=L, H=H, KV=KV, V=V, T=T, hs=hs, kvd=kvd, shared=shared, bytes=len(raw))
    return cfg, W, Tokenizer(rawtok, V)


class Tokenizer:
    """Tokenizer llama2.c (tok512.bin): BOS = 1, spasi dummy di depan, merge greedy berskor tertinggi."""

    def __init__(self, raw: bytes, V: int):
        o = 4                                        # int32 max_token_length dilewati
        self.vocab, self.scores = [], []
        for _ in range(V):
            s, n = struct.unpack("fi", raw[o:o + 8])
            o += 8
            self.vocab.append(raw[o:o + n])
            o += n
            self.scores.append(s)
        self.lookup = {}
        for i, b in enumerate(self.vocab):
            self.lookup.setdefault(b, i)

    def encode(self, text: str, bos: bool = True) -> list[int]:
        ids = [1] if bos else []
        if text:
            ids.append(self.lookup[b" "])
        for ch in text:
            b = ch.encode("utf-8")
            ids.extend([self.lookup[b]] if b in self.lookup else [x + 3 for x in b])   # fallback byte
        while True:
            best, bi, bid = -1e10, -1, -1
            for i in range(1 if bos else 0, len(ids) - 1):
                j = self.lookup.get(self.vocab[ids[i]] + self.vocab[ids[i + 1]])
                if j is not None and self.scores[j] > best:
                    best, bi, bid = self.scores[j], i, j
            if bi < 0:
                return ids
            ids[bi:bi + 2] = [bid]

    def piece(self, i: int, prev: int = -1) -> str:
        p = self.vocab[i]
        if prev == 1 and p.startswith(b" "):
            p = p[1:]
        if len(p) == 6 and p.startswith(b"<0x") and p.endswith(b">"):
            return chr(int(p[3:5], 16))
        return p.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ forward PyTorch (sekuens penuh)
class Model260K:
    """Forward float32 seluruh deret dengan mask causal. run() mengembalikan logit dan semua titik tangkap.

    Titik tangkap (nama sama dengan library LM di browser):
      embed (n, d) · attn_out[l] (n, d) · mlp_act[l] (n, d_ff) = silu(w1·x̂) * (w3·x̂) · mlp_out[l] (n, d)
      resid_post[l] (n, d) · final_scale (n, 1) = 1 / sqrt(mean(x_L²) + eps)
    """

    def __init__(self, cfg, W):
        self.c = cfg
        self.T = {k: torch.tensor(v) for k, v in W.items()}
        i = torch.arange(0, cfg["dim"], 2, dtype=torch.float32)
        self.freq = 1.0 / torch.pow(torch.tensor(10000.0), (i % cfg["hs"]) / cfg["hs"])

    @staticmethod
    def rms(x, w, eps=1e-5):
        return w * (x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps))       # eps DI DALAM akar

    def rope(self, v):
        n = v.shape[1]
        ang = torch.arange(v.shape[0], dtype=torch.float32)[:, None] * self.freq[None, : n // 2]
        c, s = torch.cos(ang), torch.sin(ang)
        out = torch.empty_like(v)
        out[:, 0::2] = v[:, 0::2] * c - v[:, 1::2] * s
        out[:, 1::2] = v[:, 0::2] * s + v[:, 1::2] * c
        return out

    @torch.no_grad()
    def run(self, ids, ablate=()):
        """ablate: himpunan pasangan ('attn'|'mlp', lapis) yang keluarannya dinolkan di semua posisi."""
        c, T = self.c, self.T
        n, H, KV, hs = len(ids), c["H"], c["KV"], c["hs"]
        x = T["emb"][torch.tensor(ids)].clone()
        cap = {"embed": x.clone(), "attn_out": [], "mlp_act": [], "mlp_out": [], "resid_post": []}
        mask = torch.full((n, n), float("-inf")).triu(1)
        for l in range(c["L"]):
            xb = self.rms(x, T["rms_att"][l])
            q = self.rope(xb @ T["wq"][l].T).view(n, H, hs).transpose(0, 1)
            k = self.rope(xb @ T["wk"][l].T).view(n, KV, hs).transpose(0, 1).repeat_interleave(H // KV, 0)
            v = (xb @ T["wv"][l].T).view(n, KV, hs).transpose(0, 1).repeat_interleave(H // KV, 0)
            att = torch.softmax((q @ k.transpose(1, 2)) / math.sqrt(hs) + mask, -1)
            a = (att @ v).transpose(0, 1).reshape(n, c["dim"]) @ T["wo"][l].T
            if ("attn", l) in ablate:
                a = torch.zeros_like(a)
            x = x + a                                                   # tulis ke stream (bukan ganti)
            cap["attn_out"].append(a)
            h = self.rms(x, T["rms_ffn"][l])
            act = F.silu(h @ T["w1"][l].T) * (h @ T["w3"][l].T)         # SwiGLU: gerbang × nilai
            m = act @ T["w2"][l].T
            if ("mlp", l) in ablate:
                m = torch.zeros_like(m)
            x = x + m
            cap["mlp_act"].append(act)
            cap["mlp_out"].append(m)
            cap["resid_post"].append(x.clone())
        inv = 1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)  # skala norm akhir
        cap["final_scale"] = inv
        logits = (T["rms_final"] * x * inv) @ T["cls"].T
        return logits, cap

    def lens(self, resid):
        """Logit lens: norm akhir + unembedding atas stream di lapis mana pun (metode milik M41)."""
        return self.rms(resid, self.T["rms_final"]) @ self.T["cls"].T
