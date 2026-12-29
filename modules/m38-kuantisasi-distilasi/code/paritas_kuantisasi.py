"""paritas_kuantisasi.py — sisi Python uji paritas kuantisasi JavaScript (lab M38) ↔ Python (llm_mini/quantize.py).

Tingkat verifikasi: [dijalankan] (torch 2.16.0+cpu + numpy, < 10 detik). Modul: M38, bagian s-proyek.
Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python paritas_kuantisasi.py          # menulis out/paritas_vektor.json
    node paritas_js.cjs                   # sisi JavaScript: kuantizer labs.js pada data yang sama, bandingkan
Isi JSON: (a) vektor 6 angka, (b) vektor yang tepat jatuh di .5 setelah dibagi s (menguji pembulatan ke genap),
(c) matriks wq layer 0 dan w2 layer 0 stories260K. Untuk tiap konfigurasi disimpan kode q (int) lengkap dan
ringkasan x^ (8 nilai pertama + jumlah + jumlah kuadrat, float64). Harapan: q identik, |Δx^| ≤ 1e-12.
Ringkasan untuk selftest browser juga dicetak (FNV-1a 32-bit atas kode q).
"""
import json
import math
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
sys.path.insert(0, str(ROOT / "project"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from llm_mini.quantize import quantize_tensor  # noqa: E402

torch.set_num_threads(4)
KONFIG = [(8, "sym", "tensor"), (8, "sym", "channel"), (4, "sym", "tensor"), (4, "sym", "channel"),
          (3, "sym", "channel"), (4, "asym", "channel"), (4, "asym", "tensor"), (2, "ternary", "channel")]


def fnv1a(kode):
    """FNV-1a 32-bit atas kode q (int32 little-endian), sama dengan fungsi fnv1a di labs.js."""
    h = 0x811C9DC5
    for b in np.asarray(kode, dtype=np.int32).tobytes():
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def ringkas(w):
    out = {}
    for bits, scheme, gran in KONFIG:
        t = torch.from_numpy(np.array(w, copy=True)) if isinstance(w, np.ndarray) else torch.tensor(w, dtype=torch.float64)
        w_hat, info = quantize_tensor(t, bits, scheme, gran)          # bobot: float32 asli; vektor contoh: float64 (sama dengan JS)
        q = info["q"].reshape(-1).tolist()
        xh64 = (info["scale"] * (info["q"].to(torch.float64) - (info["zero_point"] if info["zero_point"] is not None else 0))).reshape(-1)
        out[f"{scheme}{bits}_{gran}"] = dict(q=q, fnv=fnv1a(q), xhat8=xh64[:8].tolist(), sum=math.fsum(xh64.tolist()),
                                            sumsq=math.fsum((xh64 ** 2).tolist()))
    return out


def muat_260k():
    from huggingface_hub import hf_hub_download
    raw = open(hf_hub_download("karpathy/tinyllamas", "stories260K/stories260K.bin"), "rb").read()
    dim, hid, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    f = np.frombuffer(raw[28:], dtype=np.float32)
    kvd = dim * KV // H
    o = abs(V) * dim + L * dim                               # lewati embedding dan rms_att
    wq0 = f[o:o + dim * dim].reshape(dim, dim)
    o += L * dim * dim + 2 * L * kvd * dim + L * dim * dim + L * dim + L * hid * dim   # wq, wk, wv, wo, rms_ffn, w1
    w20 = f[o:o + dim * hid].reshape(dim, hid)
    return wq0, w20


if __name__ == "__main__":
    wq0, w20 = muat_260k()
    data = {
        "_catatan": "q identik dan x^ (float64) sama dalam 1e-12 dengan kuantizer JavaScript labs.js M38",
        "vektor6": dict(x=[[-1.30, -0.45, 0.07, 0.38, 0.91, 2.40]], hasil=ringkas([[-1.30, -0.45, 0.07, 0.38, 0.91, 2.40]])),
        "setengah": dict(x=[[2.5, -2.5, 3.5, -3.5, 7.0]], hasil=ringkas([[2.5, -2.5, 3.5, -3.5, 7.0]])),
        "wq0": dict(shape=list(wq0.shape), hasil=ringkas(wq0)),
        "w20": dict(shape=list(w20.shape), hasil=ringkas(w20)),
    }
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(data, open(HERE / "out" / "paritas_vektor.json", "w", encoding="utf-8"))
    print("setengah (sym 4 bit per tensor, s = 1): q =", data["setengah"]["hasil"]["sym4_tensor"]["q"],
          "(Math.round memberi [3, -2, 4, -3, 7])")
    for nama in ("wq0", "w20"):
        for k, v in data[nama]["hasil"].items():
            print(f"{nama:4s} {k:16s} fnv={v['fnv']:10d}  jumlah q={sum(v['q']):7d}  jumlah x^={v['sum']:.9f}")
    print("ditulis:", (HERE / "out" / "paritas_vektor.json").relative_to(HERE))
