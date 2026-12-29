"""Kalkulator "Muat di Mesinku?" — logika yang sama dengan lab-muat-di-mesinku (M00 §4).

Tingkat verifikasi: [dijalankan] (hitungan non-neural), 24 Des 2026. Tujuh vektor uji dari riset
R00 §7.4 (sidecar research/data/R00-orientasi.json, kunci vektor_uji.muat_di_mesinku) diperiksa
dengan assert.

ATURAN PRAKTIS, bukan angka pabrik:
- memori bobot  = N x (bit/8) byte; format 4-bit nyata menyimpan skala per blok sehingga sedikit
  di atas 0,5 byte per parameter (rincian di M38);
- KV cache      = 2 x L x n_kv x d_head x T x B x (bit_kv/8) byte (faktor 2: K dan V; rincian di M17;
  model dengan attention linear/terkompresi tidak mengikuti rumus ini, lihat M18);
- total         = (bobot + KV) x (1 + c), c = cadangan runtime yang diasumsikan pembaca;
- putusan       : rasio = total / (RAM_GB x 10^9); < 0,8 "muat", 0,8-1,0 "mepet", > 1,0 "tidak muat".

Jalankan dari folder ini:  python muat_di_mesinku.py
"""
BITS = {"fp32": 32, "bf16": 16, "fp16": 16, "int8": 8, "4-bit": 4}


def mem(P, prec="bf16", L=0, nkv=0, dh=0, T=0, B=1, kv_prec="bf16", overhead=0.0, ram_gb=16.0):
    """Perkiraan memori inferensi. Mengembalikan dict angka GB (10^9), GiB (2^30), rasio, putusan."""
    if min(P, L, nkv, dh, T, B, overhead, ram_gb) < 0:
        raise ValueError("masukan negatif")
    w = P * BITS[prec] / 8                              # byte bobot
    kv = 2 * L * nkv * dh * T * B * BITS[kv_prec] / 8   # byte KV cache
    tot = (w + kv) * (1 + overhead)
    r = tot / (ram_gb * 1e9)
    putusan = "muat" if r < 0.8 else ("mepet" if r <= 1.0 else "tidak muat")
    return {"bobot_GB": w / 1e9, "kv_GB": kv / 1e9, "total_GB": tot / 1e9,
            "total_GiB": tot / 2**30, "rasio": r, "putusan": putusan}


VEKTOR_UJI = [  # (masukan, keluaran yang diharapkan: bobot, kv, total GB, total GiB, rasio, putusan)
    (dict(P=124_439_808, prec="fp32", ram_gb=16, overhead=0), (0.498, 0, 0.498, 0.464, 0.031, "muat")),
    (dict(P=124_439_808, prec="fp32", L=12, nkv=12, dh=64, T=1024, kv_prec="fp32", ram_gb=16, overhead=0),
     (0.498, 0.075, 0.573, 0.534, 0.036, "muat")),
    (dict(P=8e9, prec="bf16", L=32, nkv=8, dh=128, T=8192, kv_prec="bf16", ram_gb=16, overhead=0),
     (16.0, 1.074, 17.074, 15.901, 1.067, "tidak muat")),
    (dict(P=8e9, prec="4-bit", L=32, nkv=8, dh=128, T=8192, kv_prec="bf16", ram_gb=16, overhead=0.1),
     (4.0, 1.074, 5.581, 5.198, 0.349, "muat")),
    (dict(P=117e9, prec="4-bit", ram_gb=16, overhead=0), (58.5, 0, 58.5, 54.482, 3.656, "tidak muat")),
    (dict(P=117e9, prec="4-bit", ram_gb=80, overhead=0), (58.5, 0, 58.5, 54.482, 0.731, "muat")),
    (dict(P=1.6e12, prec="bf16", ram_gb=16, overhead=0), (3200.0, 0, 3200.0, 2980.232, 200.0, "tidak muat")),
]

if __name__ == "__main__":
    kunci = ["bobot_GB", "kv_GB", "total_GB", "total_GiB", "rasio"]
    print(f"{'#':<3}{'bobot GB':>10}{'KV GB':>9}{'total GB':>10}{'total GiB':>11}{'rasio':>8}  putusan")
    for i, (masukan, harap) in enumerate(VEKTOR_UJI, 1):
        h = mem(**masukan)
        for k, e in zip(kunci, harap[:5]):
            assert abs(round(h[k], 3) - e) < 1e-9, (i, k, h[k], e)
        assert h["putusan"] == harap[5], (i, h["putusan"])
        print(f"{i:<3}{h['bobot_GB']:>10.3f}{h['kv_GB']:>9.3f}{h['total_GB']:>10.3f}"
              f"{h['total_GiB']:>11.3f}{h['rasio']:>8.3f}  {h['putusan']}")
    # MoE: memori mengikuti parameter TOTAL, compute per token mengikuti parameter AKTIF (2 FLOP/parameter)
    total, aktif = 117e9, 5.1e9   # gpt-oss-120b menurut README resmi
    print(f"gpt-oss-120b: bobot 4-bit {mem(total, '4-bit')['bobot_GB']:.1f} GB;"
          f" compute ~{2 * aktif / 1e9:.1f} GFLOP/token vs dense 117B ~{2 * total / 1e9:.0f} GFLOP/token")
    print("7/7 vektor uji cocok.")
