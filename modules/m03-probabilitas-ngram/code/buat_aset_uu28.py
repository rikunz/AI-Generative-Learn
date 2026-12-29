"""buat_aset_uu28.py — membuat aset `teks-uu28-2014` (teks UU No. 28 Tahun 2014 tentang Hak Cipta).

[dijalankan] Python 3.12 + pypdf 7.4.2 di .work/venv, 24 Des 2026. Bukan training: hanya unduh, ekstrak, bersihkan.

Resep (R03 §7.4):
1. Unduh dua PDF resmi peraturan.go.id: batang tubuh dan penjelasan.
2. Ekstrak teks per halaman dengan pypdf.
3. Buang baris kosong, penanda halaman, footer www.djpp.kemenkumham.go.id, dan header "2014, No.266 n".
4. Sambung pemenggalan "kata-\\nkata" menjadi "kata-kata", gabungkan baris dengan spasi, rapatkan spasi.
5. Teks = batang tubuh + "\\n\\n" + penjelasan (akhir baris LF).

Keluaran:
- assets/models/teks-uu28-2014.js  → VAI.assets['teks-uu28-2014'] = {text, parts, meta, ...}
- ringkasan statistik (dicocokkan dengan R03 §2.9 dan sidecar zipf_uu28_2014)

Jalankan dari akar proyek:
    .work/venv/Scripts/python.exe -I modules/m03-probabilitas-ngram/code/buat_aset_uu28.py
PDF disimpan di .work/scratch/build-M03/dl/ (diunduh sekali, lalu dipakai ulang).
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[3]
DL = ROOT / ".work" / "scratch" / "build-M03" / "dl"
OUT_JS = ROOT / "assets" / "models" / "teks-uu28-2014.js"
URLS = {
    "batang_tubuh": "https://peraturan.go.id/files/uu28-2014bt.pdf",
    "penjelasan": "https://peraturan.go.id/files/uu28-2014pjl.pdf",
}
TANGGAL = "2026-12-24"
ATRIBUSI = (
    "Teks: Undang-Undang Republik Indonesia Nomor 28 Tahun 2014 tentang Hak Cipta beserta Penjelasannya "
    "(Lembaran Negara RI Tahun 2014 No. 266; Tambahan Lembaran Negara No. 5599), diambil dari peraturan.go.id. "
    "Menurut Pasal 42 huruf b undang-undang tersebut, tidak ada Hak Cipta atas peraturan perundang-undangan. "
    "Teks dibersihkan dari nomor halaman dan header."
)


def unduh(nama: str, url: str) -> pathlib.Path:
    DL.mkdir(parents=True, exist_ok=True)
    p = DL / url.rsplit("/", 1)[-1]
    if not p.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (course-asset-builder)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            p.write_bytes(r.read())
    return p


def ekstrak(pdf: pathlib.Path) -> str:
    from pypdf import PdfReader

    halaman = []
    for i, pg in enumerate(PdfReader(str(pdf)).pages):
        halaman.append(f"\n=== PAGE {i + 1} ===\n{pg.extract_text() or ''}")
    return "".join(halaman)


def bersihkan(mentah: str) -> str:
    baris = []
    for ln in mentah.splitlines():
        s = ln.strip()
        if not s or s.startswith("=== PAGE") or "djpp.kemenkumham" in s:
            continue
        if re.fullmatch(r"(\d{4}, )?No\.\s?\d+\s+\d+", s):  # header "2014, No.266 12"
            continue
        baris.append(s)
    t = "\n".join(baris)
    t = re.sub(r"(\w)-\n(\w)", r"\1-\2", t)  # Undang-\nUndang -> Undang-Undang
    t = re.sub(r"\s*\n\s*", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def main() -> int:
    bagian = {}
    sha = {}
    for nama, url in URLS.items():
        pdf = unduh(nama, url)
        sha[nama] = hashlib.sha256(pdf.read_bytes()).hexdigest()
        bagian[nama] = bersihkan(ekstrak(pdf))
    teks = bagian["batang_tubuh"] + "\n\n" + bagian["penjelasan"]
    b = teks.encode("utf-8")
    n_bt = len(bagian["batang_tubuh"])

    # statistik untuk dicocokkan dengan riset (R03 §2.9; R06 menyebut 109.916 code point)
    kata = re.findall(r"[a-z]+(?:-[a-z]+)*", teks.lower())
    c = collections.Counter(kata)
    f = sorted(c.values(), reverse=True)
    hapax = sum(1 for v in c.values() if v == 1)
    pasal42 = "Tidak ada Hak Cipta atas hasil karya berupa" in teks
    stat = {
        "byte_utf8": len(b), "code_point": len(teks), "token_kata": len(kata), "tipe_kata": len(c),
        "hapax": hapax, "cakupan_100": round(sum(f[:100]) / len(kata), 4), "top5": c.most_common(5),
        "pasal42_ada": pasal42, "cukup_jelas": teks.lower().count("cukup jelas"),
    }
    print(json.dumps(stat, ensure_ascii=False))
    print("sha256 PDF:", sha)
    print("awal:", teks[:160])
    print("akhir:", teks[-120:])

    meta = {
        "judul": "UU No. 28 Tahun 2014 tentang Hak Cipta (batang tubuh + penjelasan)",
        "sumber": URLS, "sha256_pdf": sha, "diunduh": TANGGAL, "pypdf": "7.4.2",
        "lisensi": "Tidak ada Hak Cipta atas peraturan perundang-undangan (Pasal 42 huruf b UU 28/2014)",
        "atribusi": ATRIBUSI, "resep": "R03 §7.4; modules/m03-probabilitas-ngram/code/buat_aset_uu28.py",
        "byte_utf8": len(b), "code_point": len(teks),
    }
    js = (
        "/* teks-uu28-2014 — UU No. 28 Tahun 2014 tentang Hak Cipta (batang tubuh + penjelasan), teks bersih.\n"
        "   Tidak ada Hak Cipta atas peraturan perundang-undangan (Pasal 42 huruf b UU itu sendiri). Rincian: teks-uu28-2014.NOTICE.md.\n"
        "   Dibuat oleh modules/m03-probabilitas-ngram/code/buat_aset_uu28.py (pemilik: M03; dipakai juga M06, M08).\n"
        "   Format: VAI.assets['teks-uu28-2014'] = { text, parts: {batang_tubuh: [awal, akhir], penjelasan: [awal, akhir]}\n"
        "   (indeks code point / indeks string JS, teks tanpa karakter di luar BMP), meta, atribusi }. */\n"
        "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
        "V.assets['teks-uu28-2014'] = {\n"
        f"  meta: {json.dumps(meta, ensure_ascii=False)},\n"
        f"  atribusi: {json.dumps(ATRIBUSI, ensure_ascii=False)},\n"
        f"  parts: {{ batang_tubuh: [0, {n_bt}], penjelasan: [{n_bt + 2}, {len(teks)}] }},\n"
        f"  text: {json.dumps(teks, ensure_ascii=False)}\n"
        "}; })();\n"
    )
    # tanpa karakter di luar BMP → indeks string JS = indeks code point
    assert all(ord(ch) < 0x10000 for ch in teks), "ada karakter di luar BMP"
    OUT_JS.write_text(js, encoding="utf-8", newline="\n")
    print(f"tulis {OUT_JS.relative_to(ROOT)}: {OUT_JS.stat().st_size} byte")
    ok = len(b) == 110164 and len(kata) == 14327 and len(c) == 1547 and pasal42
    print("cocok dengan R03 (110.164 byte, 14.327 token, 1.547 tipe, Pasal 42):", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
