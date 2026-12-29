r"""Seberapa low-rank update fine-tuning nyata? Selisih dua checkpoint publik → SVD → JSON.

Modul M23 (Fine-tuning Efisien: LoRA, QLoRA & Model Merging) · rancangan: research/R23-peft-lora.md §4.3, §7.1.
Tingkat verifikasi: [dijalankan] — hanya aritmetika bobot (tanpa training, tanpa torch), CPU, ±20 detik.

Pasangan default (keduanya Apache-2.0, revisi dipin):
  base : HuggingFaceTB/SmolLM2-135M           rev 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
  ft   : HuggingFaceTB/SmolLM2-135M-Instruct  rev 12fd25f77366fa6b3b4b768ec3050bf629380bac
Untuk tiap matriks proyeksi (q, k, v, o, gate, up, down) di lapis terpilih:
  ΔW = W_ft − W_base (float64) → nilai singular σ (menurun) → energi kumulatif E(r) = Σ_{i≤r} σ_i² / Σ σ_i²
  → galat relatif aproksimasi rank-r terbaik = sqrt(1 − E(r)) (Eckart–Young, M02).
Pembanding: spektrum W_base sendiri dan matriks Gaussian acak berbentuk sama dengan norma Frobenius sama (seed 23).

Berkas safetensors dibaca langsung (8 byte panjang header + header JSON + data mentah), lalu bf16 diubah ke float32
dengan menggeser 16 bit: bf16 adalah 16 bit atas float32. Jadi skrip ini tidak butuh torch.

Pemakaian (dari folder modules/m23-peft-lora/code/):
  python delta_bobot.py                               # lapis 0 7 15 22 29, tulis out/delta.json
  python delta_bobot.py --layers 0 15 --out out/x.json
  python delta_bobot.py --base Qwen/Qwen2.5-0.5B --ft Qwen/Qwen2.5-0.5B-Instruct --base-rev main --ft-rev main   # latihan 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from huggingface_hub import hf_hub_download

BASE, BASE_REV = "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
FT, FT_REV = "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MODS = ["mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "self_attn.k_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj"]
RS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
UNGGULAN = ["L0.q_proj", "L0.v_proj", "L7.o_proj", "L15.q_proj", "L15.v_proj", "L15.down_proj", "L22.gate_proj", "L29.o_proj"]


class SafeTensors:
    """Pembaca safetensors minimal: header JSON + memmap. Cukup untuk dtype BF16/F16/F32."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")            # panjang header (uint64 little-endian)
            self.header = json.loads(f.read(n))
        self.offset = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name: str) -> np.ndarray:
        info = self.header[name]
        a, b = info["data_offsets"]
        raw = self.mm[self.offset + a: self.offset + b]
        if info["dtype"] == "BF16":                             # bf16 = 16 bit atas float32
            x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            x = raw.view(np.float16).astype(np.float32)
        elif info["dtype"] == "F32":
            x = raw.view(np.float32)
        else:
            raise ValueError(f"dtype {info['dtype']} tidak didukung")
        return x.reshape(info["shape"])


def spectrum_stats(W_base: np.ndarray, W_ft: np.ndarray, rs=RS) -> dict:
    """Statistik spektrum ΔW: σ menurun, r50/r90/r99 (rank terkecil yang menangkap 50/90/99% energi), galat rank-r."""
    d = W_ft.astype(np.float64) - W_base.astype(np.float64)
    s = np.linalg.svd(d, compute_uv=False)                      # σ menurun, panjang min(out, in)
    c = np.cumsum(s ** 2) / np.sum(s ** 2)                      # energi kumulatif E(r)
    k = lambda q: int(np.searchsorted(c, q) + 1)                # indeks pertama E ≥ q, + 1
    err = {r: float(np.sqrt(max(0.0, 1.0 - c[min(r, len(c)) - 1]))) for r in rs}
    return {"sigma": s, "r50": k(0.5), "r90": k(0.9), "r99": k(0.99), "err": err}


def ringkas(s: np.ndarray) -> list:
    """σ dibulatkan ke 4 angka penting supaya aset kecil."""
    return [float(f"{v:.4g}") for v in s]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=BASE); ap.add_argument("--base-rev", default=BASE_REV)
    ap.add_argument("--ft", default=FT); ap.add_argument("--ft-rev", default=FT_REV)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 7, 15, 22, 29])
    ap.add_argument("--out", default="out/delta.json")
    ap.add_argument("--online", action="store_true", help="izinkan unduh (default: hanya cache lokal)")
    a = ap.parse_args()
    t0 = time.time()
    pb = hf_hub_download(a.base, "model.safetensors", revision=a.base_rev, local_files_only=not a.online)
    pf = hf_hub_download(a.ft, "model.safetensors", revision=a.ft_rev, local_files_only=not a.online)
    B, F = SafeTensors(pb), SafeTensors(pf)
    print(f"base {a.base}@{a.base_rev[:7]} {os.path.getsize(pb):,} byte | ft {a.ft}@{a.ft_rev[:7]} {os.path.getsize(pf):,} byte")
    rng = np.random.default_rng(23)                              # pembanding acak, urutan sama dengan riset R23
    names = sorted(f"model.layers.{l}.{m}.weight" for l in a.layers for m in MODS)
    rows, spek = [], {}
    print("matriks         shape        |ΔW|/|W|  tak-berubah%  r50  r90  r99 | galat r8  r16   r64 | W r90 | acak r90 galat16")
    for name in names:
        wb, wf = B.get(name), F.get(name)
        assert wb.shape == wf.shape, name
        st = spectrum_stats(wb, wf)
        d = wf.astype(np.float64) - wb.astype(np.float64)
        sw = np.linalg.svd(wb.astype(np.float64), compute_uv=False)
        G = rng.standard_normal(d.shape); G *= np.linalg.norm(d) / np.linalg.norm(G)
        sg = np.linalg.svd(G, compute_uv=False)
        cw, cg = np.cumsum(sw ** 2) / np.sum(sw ** 2), np.cumsum(sg ** 2) / np.sum(sg ** 2)
        s = st["sigma"]; p = s ** 2 / np.sum(s ** 2)
        short = name.replace("model.layers.", "L").replace(".weight", "").replace("self_attn.", "").replace("mlp.", "")
        row = dict(nama=short, shape=list(wb.shape), rel_change=round(float(np.linalg.norm(d) / np.linalg.norm(wb)), 4),
                   persen_tak_berubah=round(100 * float((d == 0).mean()), 2), stable_rank=round(float(np.sum(s ** 2) / s[0] ** 2), 1),
                   eff_rank=round(float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())), 1),
                   delta_r50=st["r50"], delta_r90=st["r90"], delta_r99=st["r99"],
                   delta_err={str(r): round(v, 4) for r, v in st["err"].items()},
                   W_r90=int(np.searchsorted(cw, 0.9) + 1), rand_r90=int(np.searchsorted(cg, 0.9) + 1),
                   rand_err={str(r): round(float(np.sqrt(max(0.0, 1 - cg[min(r, len(cg)) - 1]))), 4) for r in RS})
        rows.append(row)
        spek[short] = dict(sigma_delta=ringkas(s), sigma_W=ringkas(sw), sigma_rand=ringkas(sg))
        e = row["delta_err"]
        print(f"{short:15s} {str(row['shape']):12s} {row['rel_change']:8.4f} {row['persen_tak_berubah']:8.2f}     "
              f"{row['delta_r50']:4d} {row['delta_r90']:4d} {row['delta_r99']:4d} | {e['8']:.3f} {e['16']:.3f} {e['64']:.3f} | "
              f"{row['W_r90']:5d} | {row['rand_r90']:5d} {row['rand_err']['16']:.3f}")
    l15 = [r for r in rows if r["nama"].split(".")[0] in ("L15", "L22", "L29")]
    print(f"rentang galat rank-16 lapis 15–29: {min(r['delta_err']['16'] for r in l15):.3f}–{max(r['delta_err']['16'] for r in l15):.3f}"
          f" (acak {min(r['rand_err']['16'] for r in l15):.3f}–{max(r['rand_err']['16'] for r in l15):.3f})")
    print(f"elemen tak berubah: {min(r['persen_tak_berubah'] for r in rows):.2f}–{max(r['persen_tak_berubah'] for r in rows):.2f}%")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = dict(_sumber=f"{a.base} rev {a.base_rev} dan {a.ft} rev {a.ft_rev}; ΔW = W_ft − W_base (float64); SVD numpy; modules/m23-peft-lora/code/delta_bobot.py",
               _versi=dict(numpy=np.__version__, python=sys.version.split()[0]),
               ringkasan=rows, spektrum=spek, unggulan=[u for u in UNGGULAN if u in spek])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"tulis {a.out} ({os.path.getsize(a.out):,} byte) · {len(rows)} matriks · {time.time() - t0:.1f} detik")
    return 0


if __name__ == "__main__":
    sys.exit(main())
