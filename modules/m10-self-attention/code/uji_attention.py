"""Uji smoke untuk project/llm_mini/attention.py (CausalSelfAttention).

[smoke] < 60 detik di CPU. Jalankan dari folder modules/m10-self-attention/:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\uji_attention.py
atau dengan pytest:
    ..\\..\\.work\\venv\\Scripts\\python.exe -m pytest -q code\\uji_attention.py

Yang diuji (bermakna, bukan sekadar "tidak error"):
  1. shape keluaran dan bobot; baris bobot berjumlah 1; jumlah parameter = 4C² + 4C (MHA) dan rumus GQA;
  2. jalur cepat (SDPA) = jalur eksplisit (return_attn) dalam 1e-6;
  3. kausalitas: mengubah token terakhir tidak mengubah keluaran posisi lain (selisih 0,0);
  4. KV cache: token demi token dan prefill bertahap = sekali jalan;
  5. GQA (n_kv_head < n_head): enable_gqa SDPA = repeat_interleave eksplisit;
  6. RoPE (bila rope.py milik M11 sudah diisi): jalur cepat = eksplisit dan skor hanya bergantung pada jarak;
  7. training mainan "salin token sebelumnya": loss awal ≈ ln V lalu turun jauh (bukti gradien mengalir).
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.attention import CausalSelfAttention  # noqa: E402

torch.set_num_threads(4)


@dataclass
class Cfg:
    n_embd: int = 64
    n_head: int = 4
    n_kv_head: int | None = None
    bias: bool = True
    dropout: float = 0.0
    style: str = "gpt2"


def _model(**kw):
    torch.manual_seed(0)
    return CausalSelfAttention(Cfg(**kw)).eval()


def test_shape_dan_parameter():
    m = _model()
    x = torch.randn(2, 10, 64)
    y, att = m(x, return_attn=True)
    assert y.shape == (2, 10, 64) and att.shape == (2, 4, 10, 10)
    assert torch.allclose(att.sum(-1), torch.ones(2, 4, 10), atol=1e-6)
    n = sum(p.numel() for p in m.parameters())
    assert n == 4 * 64 * 64 + 4 * 64 == 16640
    g = _model(n_kv_head=2)                       # GQA: c_attn = 64 × (4 + 2·2)·16 (+ bias), c_proj tetap
    n_g = sum(p.numel() for p in g.parameters())
    assert n_g == 64 * 128 + 128 + 64 * 64 + 64 == 12480
    return f"y {tuple(y.shape)}, att {tuple(att.shape)}, parameter MHA {n:,} (= 4C²+4C), GQA h_kv=2 {n_g:,}"


def test_cepat_sama_eksplisit():
    m = _model()
    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        d = (m(x) - m(x, return_attn=True)[0]).abs().max().item()
    assert d < 1e-6
    return f"selisih jalur SDPA vs eksplisit = {d:.1e}"


def test_kausal():
    m = _model()
    x = torch.randn(1, 10, 64)
    x2 = x.clone()
    x2[0, -1] = torch.randn(64)                    # ganti token terakhir saja
    with torch.no_grad():
        d_awal = (m(x)[0, :-1] - m(x2)[0, :-1]).abs().max().item()
        d_akhir = (m(x)[0, -1] - m(x2)[0, -1]).abs().max().item()
    assert d_awal == 0.0 and d_akhir > 0
    return f"posisi 0–8 berubah {d_awal:.1f}; posisi 9 berubah {d_akhir:.3f}"


def test_kv_cache():
    m = _model(n_kv_head=2)
    B, T, Tmax = 2, 10, 16
    x = torch.randn(B, T, 64)
    with torch.no_grad():
        full = m(x)
        buf = (torch.zeros(B, 2, Tmax, 16), torch.zeros(B, 2, Tmax, 16))
        langkah = torch.cat([m(x[:, t:t + 1], cache=buf, start_pos=t) for t in range(T)], dim=1)
        buf2 = (torch.zeros(B, 2, Tmax, 16), torch.zeros(B, 2, Tmax, 16))
        a = m(x[:, :6], cache=buf2, start_pos=0)                        # prefill 6 token
        b, att = m(x[:, 6:], cache=buf2, start_pos=6, return_attn=True)  # 4 token berikutnya sekaligus
        bertahap = torch.cat([a, b], dim=1)
        b_fast = m(x[:, 6:], cache=buf2, start_pos=6)                    # jalur cepat dengan mask rata kanan bawah
    d1, d2, d3 = ((langkah - full).abs().max().item(), (bertahap - full).abs().max().item(),
                  (b_fast - full[:, 6:]).abs().max().item())
    assert d1 < 1e-5 and d2 < 1e-5 and d3 < 1e-5 and att.shape == (B, 4, 4, 10)
    return f"token demi token {d1:.1e}; prefill 6 + 4 (eksplisit) {d2:.1e}; (SDPA) {d3:.1e}; att {tuple(att.shape)}"


def test_gqa():
    m = _model(n_kv_head=1)                        # kasus ekstrem: satu KV head (MQA)
    x = torch.randn(2, 7, 64)
    with torch.no_grad():
        d = (m(x) - m(x, return_attn=True)[0]).abs().max().item()
    assert d < 1e-6
    return f"n_kv_head = 1: SDPA enable_gqa vs repeat_interleave = {d:.1e}"


def test_rope():
    try:
        from llm_mini.rope import build_rope_cache
        cos, sin = build_rope_cache(32, 16)
    except NotImplementedError:
        return "DILEWATI: rope.py (milik M11) masih stub"
    m = _model()
    x = torch.randn(1, 8, 64)
    with torch.no_grad():
        d = (m(x, rope=(cos[:8], sin[:8])) - m(x, rope=(cos[:8], sin[:8]), return_attn=True)[0]).abs().max().item()
        _, a0 = m(x, rope=(cos[:8], sin[:8]), return_attn=True)
        _, a5 = m(x, rope=(cos[5:13], sin[5:13]), return_attn=True)      # semua posisi digeser +5
    geser = (a0 - a5).abs().max().item()
    assert d < 1e-6 and geser < 1e-5
    return f"SDPA vs eksplisit {d:.1e}; bobot tak berubah bila semua posisi digeser +5: {geser:.1e}"


def test_training_mainan():
    """Model mainan: embedding token + posisi → CausalSelfAttention → Linear. Tugas: pada posisi t keluarkan token t−1."""
    torch.manual_seed(0)
    V, T, C = 8, 12, 32
    emb, pos = nn.Embedding(V, C), nn.Embedding(T, C)
    attn = CausalSelfAttention(Cfg(n_embd=C, n_head=2))
    head = nn.Linear(C, V)
    params = [*emb.parameters(), *pos.parameters(), *attn.parameters(), *head.parameters()]
    opt = torch.optim.Adam(params, lr=1e-2)
    g = torch.Generator().manual_seed(1)
    rugi = []
    for step in range(200):
        x = torch.randint(0, V, (32, T), generator=g)
        h = emb(x) + pos(torch.arange(T))
        logits = head(attn(h))[:, 1:]                                      # prediksi untuk posisi 1..T−1
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), x[:, :-1].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        rugi.append(loss.item())
    assert abs(rugi[0] - math.log(V)) < 0.3 and rugi[-1] < 0.3 * rugi[0]
    return (f"loss awal {rugi[0]:.3f} (ln {V} = {math.log(V):.3f}) → langkah 10 {rugi[9]:.3f} → langkah 25 {rugi[24]:.3f} "
            f"→ langkah 200 {rugi[-1]:.4f}")


if __name__ == "__main__":
    t0 = time.time()
    uji = [test_shape_dan_parameter, test_cepat_sama_eksplisit, test_kausal, test_kv_cache, test_gqa, test_rope,
           test_training_mainan]
    gagal = lewat = 0
    for f in uji:
        try:
            pesan = f()
            lewat += pesan.startswith('DILEWATI')
            print(f"{'LEWAT ' if pesan.startswith('DILEWATI') else 'LOLOS '} {f.__name__:26s} {pesan}")
        except AssertionError as e:
            gagal += 1
            print(f"GAGAL  {f.__name__:26s} {e}")
    print(f"{len(uji) - gagal - lewat}/{len(uji)} lolos, {lewat} dilewati, {gagal} gagal, {time.time() - t0:.1f} s")
    sys.exit(1 if gagal else 0)
