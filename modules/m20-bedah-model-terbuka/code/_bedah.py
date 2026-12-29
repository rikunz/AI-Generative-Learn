r"""Pembantu bersama skrip bedah_*.py (M20). Membaca cache JSON di code/konfig/ hasil unduh_config.py.

Tidak ada akses jaringan di sini: semua skrip bedah bisa dijalankan ulang offline.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

KONFIG = Path(__file__).resolve().parent / "konfig"


def muat(pid: str) -> dict:
    """Rekaman konfig/<pid>.json: config mentah + metadata API (total, dtype, lisensi, sha, tanggal)."""
    p = KONFIG / f"{pid}.json"
    if not p.exists():
        raise SystemExit(f"{p} belum ada: jalankan dulu `python unduh_config.py --ids {pid}`")
    return json.loads(p.read_text(encoding="utf-8"))


def muat_header(pid: str) -> dict:
    """Ringkasan header safetensors: grup [pola_nama, dtype, shape, jumlah_tensor]."""
    p = KONFIG / f"{pid}.header.json"
    if not p.exists():
        raise SystemExit(f"{p} belum ada: jalankan dulu `python unduh_config.py --ids {pid} --header`")
    return json.loads(p.read_text(encoding="utf-8"))


def teks(cfg: dict) -> dict:
    """Bagian teks config: model multimodal menaruhnya di text_config."""
    return cfg.get("text_config", cfg)


def fisik(shape: list[int]) -> int:
    """Elemen fisik satu tensor seperti dihitung header (shape [] = skalar = 1)."""
    return math.prod(shape)


def logis(name: str, dtype: str, shape: list[int]) -> int:
    """Elemen logis menurut aturan API Hub yang disimpulkan riset R20 §2.3 (bukan dokumentasi resmi):
    tensor skala kuantisasi tidak dihitung, FP4 yang dikemas dua per byte (U8/I8) dihitung ×2,
    tensor berdimensi nol dihitung 0, buffer I64 tetap dihitung."""
    if dtype == "F8_E8M0" or name.endswith("_scales") or name.endswith("weight_scale_inv"):
        return 0
    if len(shape) == 0:
        return 0
    return fisik(shape) * (2 if dtype in ("I8", "U8") else 1)


def kelompok(header: dict, aturan: list[tuple[str, str]], hitung=logis) -> tuple[dict[str, int], list]:
    """Jumlahkan elemen per komponen. aturan: [(regex atas pola nama, nama komponen)], yang pertama cocok menang.
    Return (komponen → jumlah, daftar grup yang tidak cocok aturan mana pun)."""
    out: dict[str, int] = {}
    sisa = []
    for name, dtype, shape, n in header["grup"]:
        v = hitung(name, dtype, shape) * n
        for pat, komp in aturan:
            if re.search(pat, name):
                out[komp] = out.get(komp, 0) + v
                break
        else:
            sisa.append((name, dtype, shape, n))
    return out, sisa


def per_dtype(header: dict, hitung=fisik) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, dtype, shape, n in header["grup"]:
        v = hitung(shape) if hitung is fisik else hitung(name, dtype, shape)
        out[dtype] = out.get(dtype, 0) + v * n
    return out


def baris(nama: str, nilai: int, total: int | None = None, lebar: int = 46) -> str:
    pct = f"  {100 * nilai / total:7.3f}%" if total else ""
    return f"  {nama:{lebar}s} {nilai:>19,}{pct}"


def cek(label: str, nilai: int, harap: int) -> None:
    """assert dengan pesan yang bisa dibaca; cetak baris 'OK'."""
    assert nilai == harap, f"{label}: dapat {nilai:,}, harap {harap:,} (selisih {harap - nilai:,})"
    print(f"  OK  {label} = {nilai:,}")
