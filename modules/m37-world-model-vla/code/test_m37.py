"""test_m37.py — uji kode pendamping M37 (pytest).

[dijalankan] Empat uji pertama memeriksa vektor uji riset R37 §7 (pustaka standar + numpy, < 2 detik).
[smoke] Uji terakhir menjalankan loop training flow matching mainan (torch CPU, model 4.417 parameter, beberapa
detik) dan hanya memeriksa bahwa loss turun dan sampling 1 vs 10 langkah berperilaku seperti teori; bukan training
sungguhan.

Jalankan dari folder modul:
  ..\\..\\.work\\venv\\Scripts\\python.exe -m pytest -q code\\test_m37.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_world_model_vektor_uji():
    w = load("world_model_tabular")
    m0 = w.TabularModel(w.collect(0, seed=7))
    plan = w.bfs_plan(m0, w.START)
    assert m0.accuracy() == 94                                   # 81% benar ...
    assert "".join(w.NAMA[a] for a in plan) == "^^>>^^>>>^"
    assert w.rollout(w.real_step, w.START, plan)[-1] == (3, 0)   # ... tetapi rencana open-loop gagal
    assert len(w.mpc(m0, w.START)) - 1 == 8                     # MPC tiba dalam 8 langkah
    assert w.error_curve(m0)[0] == 0.2033 and w.error_curve(m0)[-1] == 1.26
    m400 = w.TabularModel(w.collect(400, seed=7))
    assert m400.accuracy() == 116 and max(w.error_curve(m400)) == 0
    assert w.collect(5, 7)[1] == ((2, 3), 1, (3, 2))


def test_diskretisasi_aksi():
    d = load("diskretisasi_aksi")
    assert [int(d.encode(x, 8)) for x in [-1.0, -0.3, 0.0, 0.26, 0.999, 1.0]] == [0, 2, 4, 5, 7, 7]
    assert d.max_error(256) == 0.00390625
    g = np.linspace(-1, 1, 200001)
    assert abs(np.abs(d.openvla_roundtrip(g) - g).max() - 1 / 255) < 1e-12   # 255 interval, bukan 256
    t = np.arange(0, 2.0, 1.0 / 50)
    a = d.signal(t)
    assert round(float(np.sqrt(np.mean((d.decode(d.encode(a, 16), 16) - a) ** 2))), 6) == 0.034026
    assert round(d.zoh_rmse(d.signal, 5, 64), 4) == 0.2164
    res = d.dct_compress(d.signal(np.arange(50) / 50))
    assert res is None or int(np.count_nonzero(res[0])) == 8


def test_kinematika_lengan():
    k = load("kinematika_lengan")
    assert np.allclose(k.fk([0, 0, 0])[0], [0.65, 0.0, 0.3])
    assert np.allclose(k.fk([0.5, 0.3, -0.8])[0], [0.524481, 0.286525, 0.259604], atol=1e-6)
    ref = k.reference()
    m_tok = k.metrics(k.source_tokens(ref, 256, 5), ref)
    assert (m_tok["err_mean_mm"], m_tok["loncatan_maks_mm"]) == (54.478, 175.544)
    assert k.metrics(k.source_tokens(ref, 64, 10), ref)["err_mean_mm"] == 30.723
    assert k.metrics(k.source_expert(ref, sigma=0.02), ref)["err_mean_mm"] == 19.065
    assert k.metrics(ref, ref)["jerk_rms"] == 5.195


def test_dua_sistem():
    s = load("dua_sistem")
    assert s.chunk_mode(2, 0.073, 50, 50)["fraksi_kosong"] == 0.0
    assert s.chunk_mode(0.8, 0.073, 50, 50)["fraksi_kosong"] == 0.2621
    assert s.chunk_mode(10, 0.0639, 120, 16)["fraksi_kosong"] == 0.3322
    assert s.chunk_mode(1.6, 0.18, 30, 24)["fraksi_kosong"] == 0.0306          # Latihan 37.3
    assert s.chunk_mode(1.7, 0.18, 30, 24)["fraksi_kosong"] == 0.0
    assert s.latent_mode(8, 0.15, 200) == {"langkah_per_keputusan": 30.0, "umur_min_s": 0.15, "umur_maks_s": 0.3}


def test_flow_matching_smoke():
    """[smoke] loss turun; 1 langkah Euler meruntuhkan sampel ke tengah, 10 langkah membawanya ke dekat ±0,5."""
    import torch
    f = load("flow_matching_smoke")
    torch.manual_seed(37)
    model = f.Velocity()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    with torch.no_grad():
        loss0 = sum(f.flow_loss(model).item() for _ in range(20)) / 20
    for _ in range(1500):
        loss = f.flow_loss(model)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss1 = sum(f.flow_loss(model).item() for _ in range(20)) / 20
    assert loss1 < 0.8 * loss0
    x0 = torch.randn(4000, 1, generator=torch.Generator().manual_seed(1))
    x1, x10 = f.euler_sample(model, x0, 1), f.euler_sample(model, x0, 10)
    assert (x1.abs() < 0.15).float().mean().item() > 0.6
    near = ((x10 - 0.5).abs() < 0.15) | ((x10 + 0.5).abs() < 0.15)
    assert near.float().mean().item() > 0.5
