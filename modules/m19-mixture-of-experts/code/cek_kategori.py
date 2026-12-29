"""cek_kategori.py — uji ketahanan: apakah kesimpulan spesialisasi berubah bila penanda 'kata benda' diperbaiki?

Tingkat verifikasi: [dijalankan] — inferensi CPU nanowhale-100m (tanpa training), ±20 detik + memuat bobot.
Jalankan dari folder modul: ..\\..\\.work\\venv\\Scripts\\python.exe code\\cek_kategori.py

Latar: aturan kategori riset (dipakai ekstrak_routing.py dan aset nanowhale-artefak) mencari "kata utuh" mulai dari
offset token. Token BPE dengan spasi di depan (" cat") lalu ikut menyerap kata sebelumnya ("The cat"), sehingga kata benda
yang didahului spasi jatuh ke "kata Inggris/Indonesia (lain)". Skrip ini melewati spasi depan dulu, lalu menghitung ulang
NMI dan uji permutasi. Kategori angka, tanda baca, spasi, dan kode hampir tidak terpengaruh.
"""
import sys, json, re, unicodedata
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ekstrak_routing as er                      # memuat bobot (±441 MB) di tingkat modul
import numpy as np, torch
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(er.SNAP))

def kat_baik(text, a, b, src):
    piece = text[a:b]; s = piece.strip()
    if s == "": return "spasi/indentasi"
    a2 = a + (len(piece) - len(piece.lstrip()))   # lewati spasi depan sebelum mencari kata utuh
    L, R = a2, b
    while L > 0 and (text[L - 1].isalnum() or text[L - 1] == "-"): L -= 1
    while R < len(text) and (text[R].isalnum() or text[R] == "-"): R += 1
    word = text[L:R] if s[0].isalnum() else piece
    return er.kategori(word, src)

rows = []
for src, text in er.KORPUS:
    enc = tok(text, return_offsets_mapping=True); rec = []
    er.forward(torch.tensor([enc["input_ids"]]), rec)
    toks = [[None, text[a:b], kat_baik(text, a, b, src)] for (a, b) in enc["offset_mapping"]]
    rows.append(dict(tokens=toks, rec=rec))
cats = sorted({t[2] for r in rows for t in r["tokens"]})
st = er.stats(rows, cats)
perm = [er.perm_test(rows, l, cats) for l in range(8)]
cnt = {}
for r in rows:
    for t in r["tokens"]: cnt[t[2]] = cnt.get(t[2], 0) + 1
print("token per kategori (diperbaiki):", cnt)
for s, p in zip(st, perm):
    print(f"layer {s['layer']}: NMI {s['nmi']:.3f}  MI {s['mi_nats']:.3f}  null p95 {p['null_p95']:.3f}")
M = np.array(st[4]["matrix"], float)
for c, row in zip(cats, M): print(f"  L4 {c:24s} {np.round(row / max(row.sum(), 1), 3).tolist()}")
