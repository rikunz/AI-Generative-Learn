"""M02 · shape_drill.py — sepuluh soal shape tensor dari dalam LLM, dicek dengan assert.

Tingkat verifikasi: [dijalankan] (< 5 detik di CPU). Tanpa training, tanpa bobot nyata.

    ..\\..\\.work\\venv\\Scripts\\python.exe code\\shape_drill.py            # tebak dulu, tekan Enter untuk melihat jawaban
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\shape_drill.py --jawab    # langsung cetak semua jawaban

Konfigurasi bergaya model 260 ribu parameter: B = 2, T = 5, d = 64, h = 8, dh = 8, V = 512.
Sengaja T != d supaya bug broadcasting tidak lolos diam-diam.
"""
import sys

import torch
from einops import rearrange

torch.set_num_threads(4)
if hasattr(sys.stdout, "reconfigure"):          # tanda ✓ tidak ada di cp1252 (stdout Windows yang dialihkan ke berkas/pipa)
    sys.stdout.reconfigure(encoding="utf-8")
B, T, d, h, V = 2, 5, 64, 8, 512
dh = d // h

# tensor deterministik (tanpa RNG): nilainya tidak penting, shape-nya yang diuji
x = torch.arange(B * T * d, dtype=torch.float32).reshape(B, T, d) / 1000     # (B, T, d) keluaran embedding
W_U = torch.arange(d * V, dtype=torch.float32).reshape(d, V) / 1e5            # (d, V) unembedding
W_q = torch.arange(d * d, dtype=torch.float32).reshape(d, d) / 1e4            # (d, d) proyeksi query
bias = torch.arange(d, dtype=torch.float32)                                    # (d,)

q = x @ W_q                                    # (B, T, d)
qh = q.view(B, T, h, dh).transpose(1, 2)       # (B, h, T, dh)
kh = qh                                        # pakai tensor yang sama sebagai key, cukup untuk uji shape
o = torch.einsum("bhts,bhsd->bhtd", torch.einsum("bhtd,bhsd->bhts", qh, kh), kh)

SOAL = [
    ("(B,T,d) @ (d,V): logit", lambda: x @ W_U, (2, 5, 512)),
    ("proyeksi query (B,T,d) @ (d,d)", lambda: x @ W_q, (2, 5, 64)),
    ("pecah head: q.view(B,T,h,dh).transpose(1,2)", lambda: qh, (2, 8, 5, 8)),
    ("skor: (B,h,T,dh) @ (B,h,dh,T)", lambda: qh @ kh.transpose(-2, -1), (2, 8, 5, 5)),
    ("skor lewat einsum 'bhtd,bhsd->bhts'", lambda: torch.einsum("bhtd,bhsd->bhts", qh, kh), (2, 8, 5, 5)),
    ("jumlah berbobot 'bhts,bhsd->bhtd'", lambda: o, (2, 8, 5, 8)),
    ("gabung head: o.transpose(1,2).reshape(B,T,d)", lambda: o.transpose(1, 2).reshape(B, T, d), (2, 5, 64)),
    ("gabung head: rearrange(o, 'b h t d -> b t (h d)')", lambda: rearrange(o, "b h t d -> b t (h d)"), (2, 5, 64)),
    ("bias per fitur: (B,T,d) + (d,)", lambda: x + bias, (2, 5, 64)),
    ("pusatkan per token: x - x.mean(-1, keepdim=True)", lambda: x - x.mean(-1, keepdim=True), (2, 5, 64)),
]


def main():
    jawab = "--jawab" in sys.argv or not sys.stdin.isatty()
    for i, (tanya, f, kunci) in enumerate(SOAL, 1):
        print(f"Soal {i:2d}. {tanya}")
        if not jawab:
            input("         tebak shape-nya, lalu tekan Enter ... ")
        hasil = f()
        assert tuple(hasil.shape) == kunci, (tanya, tuple(hasil.shape), kunci)
        print(f"         shape = {tuple(hasil.shape)}  ✓")
    # soal 7 dan 8 harus identik isinya, bukan hanya shape-nya
    assert torch.equal(o.transpose(1, 2).reshape(B, T, d), rearrange(o, "b h t d -> b t (h d)"))
    print("Soal 7 dan 8 identik isinya (torch.equal) ✓")
    # bonus jebakan: lupa keepdim
    try:
        x - x.mean(-1)
    except RuntimeError as e:
        print("Bonus: x - x.mean(-1) tanpa keepdim ->", e)
    print(f"Semua {len(SOAL)} soal lolos assert.")


if __name__ == "__main__":
    main()
