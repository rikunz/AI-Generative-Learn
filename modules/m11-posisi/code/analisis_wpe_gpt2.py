"""M11 · Apa yang dipelajari GPT-2 tentang posisi: PCA tabel wpe (1024 × 768) di CPU, lalu ekspor aset gpt2-wpe.

Tingkat verifikasi: [dijalankan] — hanya SATU tensor (wpe.weight, 3 MiB) yang dibaca dari model.safetensors dengan
safe_open; numpy float64; < 10 detik bila bobot sudah ada di cache (unduhan pertama model.safetensors ±523 MiB).
Sumber: openai-community/gpt2 (lisensi MIT). Tidak ada training; ini analisis bobot yang sudah jadi.
Jalankan dari folder modules/m11-posisi/:  python code/analisis_wpe_gpt2.py [--check]
(--check: cetak analisis saja, tanpa menulis assets/models/gpt2-wpe.js)
"""
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
ASET = ROOT / "assets" / "models" / "gpt2-wpe.js"
ANCHORS = [0, 1, 100, 256, 512, 768, 1023]


def load_wpe(repo: str = "openai-community/gpt2") -> tuple[np.ndarray, str]:
    """(1024, 768) float64 dan revisi snapshot. Hanya tensor wpe.weight yang dibaca dari berkas safetensors."""
    path = hf_hub_download(repo, "model.safetensors", local_files_only=True)
    with safe_open(path, framework="numpy") as sf:
        W = sf.get_tensor("wpe.weight").astype(np.float64)     # nama tensor resmi: tanpa awalan "transformer."
    return W, Path(path).parent.name


def pca(W: np.ndarray, k: int = 10) -> dict:
    """PCA dipusatkan lewat SVD. Konvensi tanda: koordinat posisi 0 positif di tiap komponen (tanda SVD sembarang)."""
    Xc = W - W.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = S ** 2 / np.sum(S ** 2)
    Z = Xc @ Vt[:k].T
    sgn = np.sign(Z[0])
    return {"evr": evr, "Z": Z * sgn, "V": Vt[:k] * sgn[:, None]}


def pe_sinusoidal(n: int, d: int, base: float = 10000.0) -> np.ndarray:
    w = base ** (-np.arange(0, d, 2) / d)
    ang = np.outer(np.arange(n), w)
    P = np.empty((n, d))
    P[:, 0::2], P[:, 1::2] = np.sin(ang), np.cos(ang)
    return P


def ganti_tanda(z: np.ndarray) -> int:
    return int((np.diff(np.sign(z)) != 0).sum())


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def export_asset(path: Path, W: np.ndarray, rev: str, res: dict, sin: dict) -> dict:
    n = W.shape[0]
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    C = Wn @ Wn.T
    idx = np.arange(0, n, 4)                                   # 256 posisi: 0, 4, …, 1020
    cos_q = np.clip(np.round(C[np.ix_(idx, idx)] * 127), -127, 127).astype(np.int8)
    anc_q = np.clip(np.round(C[ANCHORS] * 32767), -32767, 32767).astype(np.int16)
    data = {
        "format": "gpt2-wpe-v1",
        "meta": {"model": "openai-community/gpt2", "revisi": rev, "tensor": "wpe.weight", "shape": list(W.shape),
                 "lisensi": "MIT", "dibuat": "2026-12-25", "skrip": "modules/m11-posisi/code/analisis_wpe_gpt2.py",
                 "pustaka": f"numpy {np.__version__}, safetensors (safe_open), CPU",
                 "konvensi": "PCA dipusatkan (SVD float64); tanda tiap PC dibuat agar koordinat posisi 0 positif"},
        "evr": [round(float(v), 5) for v in res["evr"][:10]],
        "evrTanpa0": [round(float(v), 5) for v in pca(W[1:], 3)["evr"][:3]],
        "gantiTanda": [ganti_tanda(res["Z"][:, j]) for j in range(3)],
        "pca3": [round(float(v), 3) for v in res["Z"][:, :3].ravel()],
        "norms": [round(float(v), 3) for v in np.linalg.norm(W, axis=1)],
        "cos": {"step": 4, "n": int(len(idx)), "q": "int8", "scale": 1 / 127, "b64": b64(cos_q)},
        "anchors": {"pos": ANCHORS, "q": "int16", "scale": 1 / 32767, "b64": b64(anc_q)},
        "sin": {"d": 768, "base": 10000, "evr": [round(float(v), 5) for v in sin["evr"][:10]],
                "n90": int(np.searchsorted(np.cumsum(sin["evr"]), 0.9)) + 1,
                "gantiTanda": [ganti_tanda(sin["Z"][:, j]) for j in range(3)],
                "comps": {"q": "float32", "shape": [3, 768], "b64": b64(sin["V"][:3].astype(np.float32))}},
    }
    js = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    head = ("/* gpt2-wpe — tabel embedding posisi GPT-2 small (openai-community/gpt2, lisensi MIT) yang sudah DIRINGKAS:\n"
            "   koordinat PCA 3D 1024 posisi, varians 10 PC, norma baris, cosine 256 × 256 (int8, tiap 4 posisi), 7 baris cosine\n"
            "   penuh (int16), dan 3 komponen PCA dari PE sinusoidal d = 768 sebagai pembanding. Bobot asli tidak ikut dikemas.\n"
            "   Dibuat oleh modules/m11-posisi/code/analisis_wpe_gpt2.py; dipakai M11. Rincian: gpt2-wpe.NOTICE.md. */\n")
    path.write_text(head + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
                    f"V.assets['gpt2-wpe'] = {js};\n}})();\n", encoding="utf-8")
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(js.encode()).hexdigest(),
            "galat_cos_int8": float(np.abs(cos_q / 127 - C[np.ix_(idx, idx)]).max())}


def main() -> None:
    W, rev = load_wpe()
    print("wpe.weight:", W.shape, "| revisi", rev)
    res = pca(W)
    ev = res["evr"]
    print("varians dijelaskan PC1–PC10:", np.round(ev[:10], 5).tolist())
    print(f"3 PC = {ev[:3].sum():.4f} | 10 PC = {ev[:10].sum():.4f} | tanpa posisi 0, 3 PC = {pca(W[1:], 3)['evr'][:3].sum():.4f}")
    print("pergantian tanda PC1, PC2, PC3 sepanjang 1024 posisi:", [ganti_tanda(res["Z"][:, j]) for j in range(3)])
    for p in (0, 1, 100, 512, 768, 1023):
        print(f"  koordinat pos {p:4d}:", np.round(res["Z"][p, :3], 4).tolist())
    nrm = np.linalg.norm(W, axis=1)
    print(f"norma: pos 0 {nrm[0]:.3f} | pos 1 {nrm[1]:.3f} | pos 2 {nrm[2]:.3f} | median {np.median(nrm):.3f} | "
          f"pos 1020 {nrm[1020]:.3f} | pos 1023 {nrm[1023]:.3f} (minimum di pos {int(nrm.argmin())})")
    Wn = W / nrm[:, None]
    C = Wn @ Wn.T
    print("cosine:", " | ".join(f"({a},{b}) {C[a, b]:.4f}" for a, b in [(100, 101), (100, 110), (100, 200), (100, 500),
                                                                         (100, 1000), (0, 16), (96, 112), (96, 608)]))
    print("rata-rata cosine menurut jarak (pos ≥ 1):", " | ".join(
        f"{d}: {np.mean([C[i, i + d] for i in range(1, 1024 - d)]):.4f}" for d in (1, 10, 20, 50, 100, 200, 400, 800)))

    P = pe_sinusoidal(1024, 768)
    sin = pca(P)
    print("pembanding PE sinusoidal d = 768: 3 PC =", round(float(sin["evr"][:3].sum()), 4),
          "| PC1–PC3", np.round(sin["evr"][:3], 4).tolist(), "| komponen untuk 90% varians:",
          int(np.searchsorted(np.cumsum(sin["evr"]), 0.9)) + 1, f"(GPT-2: {int(np.searchsorted(np.cumsum(ev), 0.9)) + 1})")
    if "--check" in sys.argv:
        return
    info = export_asset(ASET, W, rev, res, sin)
    print(f"aset ditulis: {ASET.relative_to(ROOT).as_posix()} | {info['bytes']:,} byte | sha256 isi {info['sha256'][:16]}… | "
          f"galat cos int8 maks {info['galat_cos_int8']:.4f}".replace(",", "."))


if __name__ == "__main__":
    main()
