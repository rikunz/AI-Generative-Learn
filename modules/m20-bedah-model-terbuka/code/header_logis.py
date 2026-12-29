r"""Header (fisik) vs API Hub (logis): satu fungsi aturan menjelaskan selisih di empat repo.

Modul M20 · tingkat verifikasi: [dijalankan] · butuh konfig/<id>.json dan .header.json (python unduh_config.py --header).
Aturan disimpulkan riset R20 dari selisih yang cocok persis; dokumentasi resminya tidak ditemukan.
"""
import math

from _bedah import muat, muat_header


def logical_count(name: str, dtype: str, shape: list[int]) -> int:
    if dtype == "F8_E8M0" or name.endswith("_scales") or name.endswith("weight_scale_inv"):
        return 0                                   # skala kuantisasi: tidak dihitung API
    if len(shape) == 0:
        return 0                                   # tensor skalar: header menghitung 1, API 0
    return math.prod(shape) * (2 if dtype in ("I8", "U8") else 1)   # FP4 dikemas dua nilai per byte


for pid in ["gpt-oss-20b", "deepseek-v4-flash", "gemma-4-e2b-it", "kimi-k2-instruct"]:
    h, r = muat_header(pid), muat(pid)
    fisik = sum(math.prod(s) * n for _, _, s, n in h["grup"])
    logis = sum(logical_count(nm, dt, s) * n for nm, dt, s, n in h["grup"])
    skalar = sum(n for _, _, s, n in h["grup"] if len(s) == 0)
    print(f"{pid:18s} header {fisik:>17,}  logis {logis:>17,}  API {r['safetensors_total']:>17,}  "
          f"{'cocok' if logis == r['safetensors_total'] else 'BEDA ' + format(r['safetensors_total'] - logis, ',')}"
          + (f"  (tensor skalar: {skalar})" if skalar else ""))
