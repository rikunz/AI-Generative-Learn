r"""Model terbuka: skema tool dibangkitkan dari fungsi Python bertipe.  [dijalankan] transformers 5.27.1, ±4 dtk
(satu mesin, beban paralel; hampir semuanya waktu impor transformers, fungsinya sendiri < 1 dtk).

transformers.utils.get_json_schema membaca type hint dan docstring gaya Google. Anotasi "(choices: [...])" di
docstring menjadi "enum". Skema ini yang kemudian dirender template chat model menjadi token (detail token: M22).
"""
import json
import sys

from transformers.utils import get_json_schema

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def cari_fakta(nama: str, atribut: str) -> str:
    """
    Cari satu fakta dunia Bahasa Mini untuk sebuah nama.

    Args:
        nama: Nama orang dalam huruf kecil, misalnya budi.
        atribut: Atribut yang dicari (choices: ["hewan", "warna", "tempat"])
    """


print(json.dumps(get_json_schema(cari_fakta), ensure_ascii=False, indent=1))
