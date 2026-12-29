r"""stories260K dalam NumPy (semantik llama2.c run.c) untuk skrip M42: tokenizer tok512, forward dengan
tangkapan residual stream dan steering, serta generasi greedy.

Tingkat verifikasi: [dijalankan] lewat steering_cpu.py dan sae_mini.py (inferensi CPU model publik kecil, tanpa training).
Bobot dibaca dari aset kursus assets/models/stories260k.js (karpathy/tinyllamas, MIT; base64 berkas asli), jadi skrip
tidak butuh unduhan. Diadaptasi dari skrip riset M42 (s260k.py, hanya dibaca).

Konvensi lapis sama dengan R42 §3.6 dan LM.js:
    resid_pre[l] = residual stream yang masuk blok l (l = 0…4); resid_pre[5] = sesudah blok terakhir, sebelum norm akhir.
    Steering (l, v, alpha, mulai): x[mulai:] += alpha * v di resid_pre[l]. Di LM.js titik yang sama = steer.layer = l − 1
    (LM menambahkan vektor di akhir blok l − 1, yaitu resid_post[l − 1] = resid_pre[l]).
"""
from __future__ import annotations

import base64
import os
import re
import struct
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASET = ROOT / "assets" / "models" / "stories260k.js"
_js = ASET.read_text(encoding="utf-8")
BIN = base64.b64decode(re.search(r"bin: '([^']+)'", _js).group(1))     # stories260K.bin (1.056.540 byte)
TOK = base64.b64decode(re.search(r"tok: '([^']+)'", _js).group(1))     # tok512.bin (6.227 byte)
del _js

dim, hid, L, H, KV, V, S = struct.unpack("7i", BIN[:28])
shared = V > 0
V = abs(V)
hs, kvd = dim // H, dim * KV // H
_f = np.frombuffer(BIN, dtype=np.float32, offset=28)
_o = [0]


def _take(*shape):
    n = int(np.prod(shape))
    a = _f[_o[0]:_o[0] + n].reshape(shape)
    _o[0] += n
    return a


W = {"emb": _take(V, dim), "rms_att": _take(L, dim), "wq": _take(L, dim, dim), "wk": _take(L, kvd, dim),
     "wv": _take(L, kvd, dim), "wo": _take(L, dim, dim), "rms_ffn": _take(L, dim), "w1": _take(L, hid, dim),
     "w2": _take(L, dim, hid), "w3": _take(L, hid, dim), "rms_final": _take(dim)}
_take(S, hs // 2)
_take(S, hs // 2)                                                    # tabel freq_cis lama (RoPE dihitung ulang)
W["wcls"] = W["emb"] if shared else _take(V, dim)

# ---- tokenizer llama2.c (tok512.bin): encode persis run.c dan LM.tok.encode di JavaScript
_q, vocab, scores = 4, [], []
for _ in range(V):
    sc, ln = struct.unpack("fi", TOK[_q:_q + 8])
    _q += 8
    vocab.append(TOK[_q:_q + ln])
    _q += ln
    scores.append(sc)
lookup = {v: i for i, v in enumerate(vocab)}
tokstr = [v.decode("utf-8", "replace") for v in vocab]


def piece(prev: int, t: int) -> bytes:
    s = vocab[t]
    if prev == 1 and s.startswith(b" "):
        s = s[1:]
    if s.startswith(b"<0x") and s.endswith(b">") and len(s) == 6:
        s = bytes([int(s[3:5], 16)])
    return s


def encode(text: str, bos: bool = True) -> list[int]:
    ids = [lookup[b" "]] if text else []
    for ch in text:                                                  # karakter dulu, fallback byte (+3)
        b = ch.encode("utf-8")
        if b in lookup:
            ids.append(lookup[b])
        else:
            ids += [x + 3 for x in b]
    while True:                                                      # merge greedy berskor tertinggi
        best, bi, bid = -1e10, -1, -1
        for i in range(len(ids) - 1):
            m = vocab[ids[i]] + vocab[ids[i + 1]]
            if m in lookup and scores[lookup[m]] > best:
                best, bi, bid = scores[lookup[m]], i, lookup[m]
        if bi < 0:
            break
        ids = ids[:bi] + [bid] + ids[bi + 2:]
    return ([1] if bos else []) + ids


def decode(ids: list[int]) -> str:
    return b"".join(piece(ids[i - 1], ids[i]) for i in range(1, len(ids)) if ids[i] not in (1, 2)).decode("utf-8", "replace")


def rms(x, w):
    return w * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5))


_inv = 1.0 / (10000.0 ** ((np.arange(0, dim, 2) % hs) / hs))


def rope(v, pos, n):
    ang = pos[:, None] * _inv[None, : n // 2]
    c, s = np.cos(ang), np.sin(ang)
    v0, v1 = v[:, 0::2], v[:, 1::2]
    out = np.empty_like(v)
    out[:, 0::2] = v0 * c - v1 * s
    out[:, 1::2] = v0 * s + v1 * c
    return out


def forward(ids, steer=None, capture=False):
    """Logit (T, V) untuk deret ids. steer = (lapis, v, alpha, mulai=0): x[mulai:] += alpha·v di resid_pre[lapis].
    capture=True → juga kembalikan resid_pre (list L + 1 array (T, dim))."""
    T = len(ids)
    x = W["emb"][ids].astype(np.float32).copy()
    pos = np.arange(T, dtype=np.float32)
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
    res = []
    for l in range(L + 1):
        if steer is not None and steer[0] == l:
            st = steer[3] if len(steer) > 3 else 0
            x[st:] = x[st:] + np.float32(steer[2]) * np.asarray(steer[1], dtype=np.float32)
        if capture:
            res.append(x.copy())
        if l == L:
            break
        xb = rms(x, W["rms_att"][l])
        qv, kv_, vv = rope(xb @ W["wq"][l].T, pos, dim), rope(xb @ W["wk"][l].T, pos, kvd), xb @ W["wv"][l].T
        out = np.empty((T, dim), np.float32)
        for h in range(H):                                           # GQA: 8 head query, 4 head key/value
            g = h // (H // KV)
            sc = qv[:, h * hs:(h + 1) * hs] @ kv_[:, g * hs:(g + 1) * hs].T / np.sqrt(np.float32(hs)) + mask
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            out[:, h * hs:(h + 1) * hs] = sc @ vv[:, g * hs:(g + 1) * hs]
        x = x + out @ W["wo"][l].T
        xb = rms(x, W["rms_ffn"][l])
        z1, z3 = xb @ W["w1"][l].T, xb @ W["w3"][l].T
        x = x + (z1 / (1 + np.exp(-z1)) * z3) @ W["w2"][l].T          # SwiGLU
    logits = rms(x, W["rms_final"]) @ W["wcls"].T
    return (logits, res) if capture else logits


def greedy(prompt: str, n: int = 50, steer=None) -> list[int]:
    """Generasi greedy n token; steering ikut diteruskan ke setiap forward (deret dihitung ulang tiap langkah)."""
    ids = encode(prompt)
    for _ in range(n):
        nx = int(np.argmax(forward(ids, steer)[-1]))
        if nx == 1:
            break
        ids.append(nx)
    return ids


def bin_path() -> str:
    """Path stories260K.bin untuk GPT.from_llama2c (project/llm_mini). Pakai salinan cache Hugging Face kursus bila ada
    (revisi 0bd21da7…, sama dengan aset); bila tidak ada, tulis isi aset ke folder sementara sistem."""
    hf = ROOT / ".work" / "cache" / "hf" / "hub" / "models--karpathy--tinyllamas" / "snapshots"
    for p in sorted(hf.glob("*/stories260K/stories260K.bin")):
        if p.stat().st_size == len(BIN) and p.read_bytes() == BIN:
            return str(p)
    p = Path(tempfile.gettempdir()) / "m42_stories260K.bin"
    if not p.exists() or p.stat().st_size != len(BIN):
        p.write_bytes(BIN)
    return str(p)


def korpus260k() -> list[str]:
    """300 cerita aset korpus260k (dibangkitkan stories260K, MIT; milik M01)."""
    import json
    js = (ROOT / "assets" / "models" / "korpus260k.js").read_text(encoding="utf-8")
    return json.loads(re.search(r"cerita: (\[.*?\])\s*\};", js, re.S).group(1))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ids = encode("Once upon a time")
    print("dim", dim, "hidden", hid, "lapis", L, "head", H, "kv", KV, "vocab", V, "| encode:", ids)
    lg = forward(ids)[-1]
    p = np.exp(lg - lg.max()); p /= p.sum()
    print("p(',') sesudah prompt:", round(float(p[lookup[b","]]), 4))
