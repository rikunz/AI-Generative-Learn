"""Membaca versi library dengan benar — M00 §5 (s-toolchain).

Tingkat verifikasi: [dijalankan] di venv kursus (.work/venv, Python 3.12, CPU), 24 Des 2026.

Pelajaran:
1. torch.__version__ bertipe TorchVersion (subkelas str) sehingga dibandingkan secara semantik.
2. transformers.__version__ adalah str biasa: perbandingan string membandingkan karakter demi karakter,
   jadi "5.27.1" < "5.3" bernilai True (karakter '2' < '3').
3. Selalu bandingkan versi dengan packaging.version.Version.

Jalankan dari folder ini:  python cek_versi.py
"""
from importlib import metadata

import torch
import transformers
from packaging.version import Version

# 1) versi dan tipenya
print("torch       :", torch.__version__, "| tipe:", type(torch.__version__).__name__)
print("transformers:", transformers.__version__, "| tipe:", type(transformers.__version__).__name__)
print("metadata    : torch", metadata.version("torch"), "(tanpa akhiran +cpu)")

# 2) perbandingan: aman untuk TorchVersion, keliru untuk str biasa
print('torch.__version__ < "2.10"      ->', torch.__version__ < "2.10")    # semantik: 2.16 > 2.10
print('"5.27.1" < "5.3" (string)       ->', "5.27.1" < "5.3")              # jebakan: True
print('Version("5.27.1") < Version("5.3") ->', Version("5.27.1") < Version("5.3"))

# 3) pola yang benar untuk memeriksa syarat minimum
syarat = {"torch": "2.6", "transformers": "5.0"}
for nama, minimum in syarat.items():
    terpasang = Version(metadata.version(nama))
    print(f"{nama:<12} {terpasang} >= {minimum}? {terpasang >= Version(minimum)}")

# 4) mengurutkan versi: sebagai string vs sebagai Version
daftar = ["5.3", "5.27.1", "5.10.0", "5.9.2"]
print("urut string :", sorted(daftar))
print("urut Version:", sorted(daftar, key=Version))
v = Version(str(torch.__version__))
print("komponen    :", v.release, "| lokal:", v.local, "| publik:", v.public)
