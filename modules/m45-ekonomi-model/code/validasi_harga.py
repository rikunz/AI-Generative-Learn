r"""Validasi tabel harga: setiap baris wajib punya URL https dan tanggal baca, dan angkanya masuk akal.  [dijalankan]

Pemakaian (dari root proyek):
    .work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\validasi_harga.py [berkas]

``berkas`` boleh sidecar riset (research/data/R45-ekonomi-model.json) atau aset kursus
(assets/models/harga-snapshot.js, default). Keluar dengan kode 1 bila ada masalah, jadi bisa dipasang di CI
sebelum tabel harga baru dipakai kalkulator.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def muat_baris(path: Path) -> list[dict]:
    teks = path.read_text(encoding="utf-8")
    if path.suffix == ".js":  # aset: ... = {JSON};
        teks = teks[teks.index("= {") + 2: teks.rindex("};") + 1]
    d = json.loads(teks)
    return d["harga_snapshot"]["model"] if "harga_snapshot" in d else d["model"]


def validasi(rows: list[dict]) -> list[str]:
    """Kembalikan daftar masalah (kosong = lolos)."""
    err = []
    for r in rows:
        rid = r.get("id", "?")
        if not str(r.get("url", "")).startswith("https://"):
            err.append(f"{rid}: url hilang/tidak https")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r.get("tanggal_baca", ""))):
            err.append(f"{rid}: tanggal_baca bukan YYYY-MM-DD")
        for k in ("p_in", "p_out"):
            if not isinstance(r.get(k), (int, float)) or r[k] < 0:
                err.append(f"{rid}: {k} tidak valid")
        if r.get("p_cache") is not None and r["p_cache"] > r.get("p_in", 0):
            err.append(f"{rid}: cache read > input")
        if r.get("p_out", 0) < r.get("p_in", 0):
            err.append(f"{rid}: output < input (cek ulang)")
        if r.get("ambang") is not None:
            L = r.get("long") or {}
            if not L:
                err.append(f"{rid}: ambang tanpa tarif long")
            elif L.get("p_in", 0) < r["p_in"] or L.get("p_out", 0) < r["p_out"]:
                err.append(f"{rid}: tarif long < short")
            if r.get("ambang_inklusif") not in (True, False):
                err.append(f"{rid}: ambang tanpa keterangan inklusif/eksklusif")
    return err


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else ROOT / "assets" / "models" / "harga-snapshot.js"
    rows = muat_baris(path)
    e = validasi(rows)
    print(f"{path.name}: {len(rows)} baris, {len(e)} masalah")
    for x in e:
        print(" -", x)
    vendor = sorted({r["vendor"] for r in rows})
    tanggal = sorted({r["tanggal_baca"] for r in rows})
    print("vendor:", ", ".join(vendor), "| tanggal baca:", ", ".join(tanggal))
    rasio = sorted({round(r["p_out"] / r["p_in"], 2) for r in rows})
    print("rasio output/input yang muncul:", rasio)
    # uji negatif: baris rusak harus tertangkap
    rusak = [dict(id="x", url="http://a", tanggal_baca="24-12-2026", p_in=2, p_out=1, p_cache=3, ambang=1000, long={})]
    print("uji negatif:", validasi(rusak))
    return 1 if e else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv))
