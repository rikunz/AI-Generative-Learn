"""validasi_frontier.py — memeriksa bahwa setiap baris data frontier punya URL, tanggal, dan label yang sah.

Tingkat verifikasi: [dijalankan] (Python 3.12, hanya pustaka standar).

Pemakaian (dari folder modules/m44-frontier-2026):
    python code/validasi_frontier.py ../../research/data/R44-frontier-2026.json
    python code/validasi_frontier.py ../../assets/models/frontier-data.js
    python code/validasi_frontier.py ../../assets/models/frontier-data.js --uji-negatif

Keluar 0 bila semua baris sah, 1 bila ada pelanggaran. Dengan --uji-negatif, tiga baris sengaja
dirusak; skrip keluar 0 bila ketiga kerusakan itu tertangkap.

Aturannya mengikuti R44 §4.1:
- tiap dataset wajib punya _sumber dan _tanggal;
- tiap klaim wajib punya URL http(s), tanggal sumber YYYY-MM-DD (atau YYYY-MM bila hari tidak
  diketahui), label resmi | terukur | spekulasi, dan kutipan; baris spekulasi wajib menulis asal-usul;
- tiap sel matriks keterbukaan wajib berstatus rinci | singkat | tidak dan punya URL;
- tiap sel enam alasan wajib berkekuatan 0 | 1 | 2 dan punya URL + tanggal;
- tiap rilis linimasa wajib punya URL + tanggal; tiap baris tier wajib punya URL harga.
"""
import copy
import json
import sys
from collections import Counter
from datetime import date

LABEL = {"resmi", "terukur", "spekulasi"}
STATUS = {"rinci", "singkat", "tidak"}
KUNCI_ASET = "V.assets['frontier-data'] = "


def cek_url(x):
    """URL sah = string berawalan http:// atau https:// tanpa spasi."""
    return isinstance(x, str) and x.startswith(("http://", "https://")) and len(x) > 10 and not any(c.isspace() for c in x)


def cek_tgl(x):
    """Tanggal sah = YYYY-MM-DD yang benar-benar ada di kalender, atau YYYY-MM."""
    if not isinstance(x, str):
        return False
    if len(x) == 10:
        try:
            date.fromisoformat(x)
            return True
        except ValueError:
            return False
    if len(x) == 7 and x[4] == "-" and x[:4].isdigit() and x[5:].isdigit():
        return 1 <= int(x[5:]) <= 12
    return False


def baca(path):
    """Baca sidecar JSON riset atau aset .js yang mengisi VAI.assets['frontier-data']."""
    teks = open(path, encoding="utf-8").read()   # teks memuat "–", "≈", "×": wajib utf-8
    if path.endswith(".js"):
        awal = teks.index(KUNCI_ASET) + len(KUNCI_ASET)
        akhir = teks.rindex("};") + 1
        teks = teks[awal:akhir]
    return json.loads(teks)


def validasi(data):
    salah = []
    for nama, ds in data.items():
        if nama in ("meta", "format"):
            continue
        if not isinstance(ds, dict) or "_sumber" not in ds or "_tanggal" not in ds:
            salah.append(f"{nama}: dataset tanpa _sumber/_tanggal")
    for b in data["klaim_berlabel"]["baris"]:
        i = b.get("id", "?")
        if not cek_url(b.get("url")):
            salah.append(f"{i}: URL tidak sah")
        if not cek_tgl(b.get("tanggal_sumber")):
            salah.append(f"{i}: tanggal_sumber tidak sah")
        if b.get("label") not in LABEL:
            salah.append(f"{i}: label {b.get('label')!r} di luar {sorted(LABEL)}")
        if not b.get("kutipan"):
            salah.append(f"{i}: kutipan/asal-usul kosong")
        if b.get("label") == "spekulasi" and "Asal-usul" not in b.get("kutipan", ""):
            salah.append(f"{i}: baris spekulasi wajib menulis asal-usul")
    for v in data["matriks_keterbukaan"]["baris"]:
        for asp, c in v["sel"].items():
            if c.get("status") not in STATUS:
                salah.append(f"matriks {v['vendor']}/{asp}: status tidak sah")
            if not cek_url(c.get("url")):
                salah.append(f"matriks {v['vendor']}/{asp}: URL tidak sah")
    for kel, sel in data["enam_alasan"]["sel"].items():
        for j, c in enumerate(sel):
            if c.get("kekuatan") not in (0, 1, 2):
                salah.append(f"enam_alasan {kel}/{j + 1}: kekuatan tidak sah")
            if not cek_url(c.get("url")) or not cek_tgl(c.get("tanggal")):
                salah.append(f"enam_alasan {kel}/{j + 1}: URL/tanggal tidak sah")
    for b in data["linimasa_rilis"]["baris"]:
        if not cek_url(b.get("url")) or not cek_tgl(b.get("tanggal")):
            salah.append(f"linimasa {b.get('model')}: URL/tanggal tidak sah")
    for b in data["snapshot_tier"]["baris"]:
        if not cek_url(b.get("url_harga")):
            salah.append(f"tier {b.get('model')}: URL harga tidak sah")
    return salah


def ringkas(data):
    k = data["klaim_berlabel"]["baris"]
    lab = Counter(b["label"] for b in k)
    print(f"klaim: {len(k)} baris; label: {dict(sorted(lab.items()))}; kuis: {sum(1 for b in k if b.get('kuis'))}")
    print(f"matriks: {len(data['matriks_keterbukaan']['baris'])} vendor; "
          f"linimasa: {len(data['linimasa_rilis']['baris'])} rilis; tier: {len(data['snapshot_tier']['baris'])} model")


def uji_negatif(data):
    """Rusak tiga baris dengan sengaja; validator harus menangkap ketiganya."""
    d = copy.deepcopy(data)
    b = d["klaim_berlabel"]["baris"]
    b[0]["label"] = "rumor"                     # K001
    b[1]["url"] = "arxiv.org/abs/2606.19348"    # K002: tanpa skema http(s)
    b[2]["tanggal_sumber"] = "26-04-2026"       # K003: urutan salah
    salah = validasi(d)
    print(salah)
    return len(salah) == 3


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../../research/data/R44-frontier-2026.json"
    data = baca(path)
    if "--uji-negatif" in sys.argv:
        sys.exit(0 if uji_negatif(data) else 1)
    ringkas(data)
    salah = validasi(data)
    if salah:
        print(f"GAGAL: {len(salah)} pelanggaran")
        for s in salah[:20]:
            print("  -", s)
        sys.exit(1)
    print("OK: setiap baris punya URL, tanggal, dan label/status yang sah")
