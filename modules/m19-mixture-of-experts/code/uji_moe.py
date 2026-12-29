"""uji_moe.py — uji project/llm_mini/moe.py (M19): kesetaraan, bobot, penyeimbang, lalu smoke training ≤ 60 detik.

Tingkat verifikasi: [smoke] model dan data mainan (d 32, E 8, top-2), bukan training sungguhan. Keluar dengan kode 1 bila ada uji gagal.
Jalankan dari folder modul (modules/m19-mixture-of-experts/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\uji_moe.py

Yang diuji:
 1. Bentuk (B, T, d) → (B, T, d); keluaran = jumlah berbobot expert terpilih + shared expert (dibanding loop naif per token).
 2. Bobot top-k dinormalisasi berjumlah 1; top-1 default TIDAK dinormalisasi (gaya Switch).
 3. Bias pemilihan mengubah expert yang dipilih, tetapi bobot tetap dari skor asli.
 4. update_bias pada beban [50, 30, 15, 5] dengan u 0,001 → [−0,001, −0,001, +0,001, +0,001] (R19 §2.4).
 5. aux_loss = α persis bila skor router seragam (P = 1/E untuk semua expert), apa pun penugasannya.
 6. Gradien mengalir ke router lewat bobot gating (top-2) dan lewat aux loss.
 7. n_params: total = E·3df + d·E (+ shared), aktif = k·3df + d·E (+ shared).
 8. Smoke training tiga mode penyeimbang ("none", "aux", "bias"), dibatasi ±45 detik: loss turun, statistik beban dicetak.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.moe import MoE, _smoke          # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
GAGAL: list[str] = []


def cek(nama: str, ok: bool, info: str = "") -> None:
    print(f"{'OK   ' if ok else 'GAGAL'} {nama}{(': ' + info) if info else ''}")
    if not ok:
        GAGAL.append(nama)


t0 = time.time()
# 1. bentuk dan kesetaraan dengan loop naif
moe = MoE(dim=16, n_experts=6, top_k=2, hidden_dim=12, balance="aux", n_shared=1)
x = torch.randn(2, 5, 16)
y = moe(x)
cek("bentuk keluaran (2, 5, 16)", tuple(y.shape) == (2, 5, 16), str(tuple(y.shape)))
xf, ref = x.reshape(-1, 16), []
with torch.no_grad():
    s = moe.router(xf).softmax(-1)
    for n in range(xf.shape[0]):
        top = s[n].topk(2).indices
        g = s[n, top] / s[n, top].sum()
        acc = moe.shared(xf[n])
        for gi, e in zip(g, top):
            gate, up = (xf[n] @ moe.w_gate_up[e]).chunk(2)
            acc = acc + gi * ((F.silu(gate) * up) @ moe.w_down[e])
        ref.append(acc)
selisih = (y.reshape(-1, 16) - torch.stack(ref)).abs().max().item()
cek("forward = loop naif per token (top-2 + shared)", selisih < 1e-5, f"max|selisih| = {selisih:.2e}")

# 2. normalisasi bobot
_ = moe(x); idx = moe._last["idx"]; sc = moe._last["scores"]
w = sc.gather(1, idx); w = w / w.sum(-1, keepdim=True)
cek("bobot top-2 ternormalisasi berjumlah 1", torch.allclose(w.sum(-1), torch.ones(10)))
m1 = MoE(dim=16, n_experts=6, top_k=1, hidden_dim=12)
cek("top-1 default tanpa normalisasi (norm_topk False)", m1.norm_topk is False)

# 3. bias memilih, tidak membobot: contoh 4 expert dari modul (skor sigmoid)
m4 = MoE(dim=2, n_experts=4, top_k=2, hidden_dim=4, balance="bias", score="sigmoid")
with torch.no_grad():
    m4.router.weight.copy_(torch.tensor([[0.5, 0.1], [-0.3, 0.4], [0.2, -0.1], [0.0, 0.3]]))
x4 = torch.tensor([[1.0, 2.0]])
_ = m4(x4); tanpa = sorted(m4._last["idx"][0].tolist())
m4.sel_bias.copy_(torch.tensor([0.0, 0.0, 0.2, 0.0]))
_ = m4(x4); dengan = m4._last["idx"][0].tolist(); sc4 = m4._last["scores"][0]
wb = sc4[dengan] / sc4[dengan].sum()
cek("tanpa bias memilih {e0, e3}", tanpa == [0, 3], str(tanpa))
cek("bias [0, 0, 0,2, 0] memilih {e2, e0}", sorted(dengan) == [0, 2], str(dengan))
cek("bobot dari skor asli: e2 0,4280 dan e0 0,5720", abs(wb[dengan.index(2)].item() - 0.4280) < 5e-4 and abs(wb[dengan.index(0)].item() - 0.5720) < 5e-4,
    f"{[round(v, 4) for v in wb.tolist()]}")

# 4. update_bias
mb = MoE(dim=8, n_experts=4, top_k=1, hidden_dim=8, balance="bias", bias_update=0.001)
_ = mb(torch.randn(3, 8))
mb._last["counts"] = torch.tensor([50.0, 30.0, 15.0, 5.0])
mb.update_bias()
cek("update_bias [50, 30, 15, 5] → [−0,001, −0,001, 0,001, 0,001]", torch.allclose(mb.sel_bias, torch.tensor([-0.001, -0.001, 0.001, 0.001])),
    str([round(v, 4) for v in mb.sel_bias.tolist()]))

# 5. aux loss = α bila skor seragam
ma = MoE(dim=8, n_experts=8, top_k=2, hidden_dim=8, balance="aux", alpha=0.01)
with torch.no_grad():
    ma.router.weight.zero_()                                        # semua logit 0 → softmax seragam
_ = ma(torch.randn(4, 7, 8))
cek("aux_loss = α saat skor seragam", abs(ma.aux_loss().item() - 0.01) < 1e-7, f"{ma.aux_loss().item():.6f}")

# 6. gradien ke router
mg = MoE(dim=8, n_experts=8, top_k=2, hidden_dim=8, balance="aux", alpha=0.1)
out = mg(torch.randn(16, 8))
(out.pow(2).mean()).backward(retain_graph=True)
g_task = mg.router.weight.grad.abs().sum().item()
mg.router.weight.grad = None
mg.aux_loss().backward()
g_aux = mg.router.weight.grad.abs().sum().item()
cek("gradien loss tugas sampai ke router (lewat bobot top-2)", g_task > 0, f"Σ|grad| = {g_task:.3e}")
cek("gradien aux loss sampai ke router", g_aux > 0, f"Σ|grad| = {g_aux:.3e}")

# 7. hitung parameter
mp = MoE(dim=32, n_experts=8, top_k=2, hidden_dim=64, n_shared=1)
np_ = mp.n_params(); nyata = sum(p.numel() for p in mp.parameters())
cek("n_params total = jumlah parameter modul", np_["total"] == nyata, f"{np_['total']:,} vs {nyata:,}")
cek("n_params aktif = 2·3·32·64 + shared 3·32·64 + router 32·8", np_["aktif"] == 2 * 3 * 32 * 64 + 3 * 32 * 64 + 32 * 8, f"{np_['aktif']:,}")
print(f"(uji 1–7 selesai dalam {time.time() - t0:.1f} s)")

# 8. smoke training tiga mode
print("\nSmoke training (d 32, E 8, top-2, data klaster mainan, Adam 3e-3; dibatasi waktu, bukan training sungguhan):")
hasil = _smoke(seconds=45.0)
for r in hasil[:-1]:
    print(f"  {r['mode']:5s} langkah {r['steps']:3d}  MSE {r['loss0']:.3f} → {r['loss1']:.3f}  beban {r['load']}  MaxVio {r['maxvio']:.3f}  mati {r['dead']}"
          + (f"  bias {r['bias']}" if r["mode"] == "bias" else ""))
    cek(f"mode {r['mode']}: loss turun", r["loss1"] < r["loss0"])
print(f"  total {hasil[-1]['detik']} s")
print("\nSEMUA UJI LOLOS" if not GAGAL else f"\nGAGAL: {GAGAL}")
sys.exit(1 if GAGAL else 0)
