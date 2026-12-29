"""M11 · Posisi relatif: fungsi bucket T5 dan kemiringan ALiBi, ditulis ulang lalu dibandingkan dengan pustaka.

Tingkat verifikasi: [dijalankan] — CPU, < 3 detik termasuk impor transformers.
Fungsi pustaka yang dibandingkan bersifat privat (T5Attention._relative_position_bucket, bloom _get_alibi_slopes),
jadi kode kursus memakai versi tulis-ulang di bawah dan pustaka hanya sebagai pembanding.
Jalankan dari folder modules/m11-posisi/:  python code/skema_relatif.py
"""
import math

import torch

torch.set_num_threads(4)


def t5_bucket(rp: int, bidirectional: bool = True, num_buckets: int = 32, max_distance: int = 128) -> int:
    """rp = posisi key − posisi query. Setengah bucket eksak, setengah logaritmik sampai max_distance."""
    ret = 0
    if bidirectional:
        num_buckets //= 2                     # 16 untuk key di kiri, 16 untuk key di kanan
        ret = num_buckets if rp > 0 else 0
        n = abs(rp)
    else:
        n = -min(rp, 0)                       # decoder: key di kanan dianggap jarak 0 (lagipula tertutup mask)
    max_exact = num_buckets // 2
    if n < max_exact:
        return ret + n
    v = max_exact + int(math.log(n / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact))
    return ret + min(v, num_buckets - 1)


def alibi_slopes(n_heads: int) -> list[float]:
    """Press dkk. (2022): deret geometrik mulai 2^(−8/n) dengan rasio yang sama. Bila n bukan pangkat 2 (cara BLOOM):
    ambil deret pangkat dua terdekat di bawahnya, lalu tambahkan suku bernomor ganjil dari deret untuk 2× jumlah itu."""
    p = 2 ** math.floor(math.log2(n_heads))
    start = 2 ** (-8 / p)
    s = [start ** (i + 1) for i in range(p)]
    if p != n_heads:
        start2 = 2 ** (-8 / (2 * p))
        s += [start2 ** (2 * i + 1) for i in range(min(p, n_heads - p))]
    return s


def alibi_bias(n: int, slope: float) -> list[list[float]]:
    """Bias causal n × n: −slope·(i − j) untuk j ≤ i; −inf untuk j > i (masa depan)."""
    return [[-slope * (i - j) if j <= i else -math.inf for j in range(n)] for i in range(n)]


def main() -> None:
    from transformers.models.bloom.modeling_bloom import _get_alibi_slopes
    from transformers.models.t5.modeling_t5 import T5Attention

    rel = [-1000, -200, -128, -127, -100, -64, -32, -20, -16, -15, -9, -8, -7, -1, 0,
           1, 7, 8, 9, 15, 16, 20, 32, 64, 100, 127, 128, 200, 1000]
    for bi in (True, False):
        mine = [t5_bucket(r, bi) for r in rel]
        lib = T5Attention._relative_position_bucket(torch.tensor(rel), bidirectional=bi,
                                                   num_buckets=32, max_distance=128).tolist()
        print(f"T5 {'dua arah' if bi else 'causal  '}: identik dengan pustaka = {mine == lib}")
        print("   ", " ".join(f"{r}:{b}" for r, b in zip(rel, mine)))
    print("hitung tangan dua arah (B = 16, max_exact = 8): n=16 →", t5_bucket(-16), "| n=20 →", t5_bucket(-20),
          "| n=100 →", t5_bucket(-100), "| causal n=20 →", t5_bucket(-20, False))

    for h in (4, 8, 12, 16):
        mine = alibi_slopes(h)
        lib = _get_alibi_slopes(h, torch.device("cpu")).tolist()
        err = max(abs(a - b) for a, b in zip(mine, lib))
        print(f"ALiBi {h:2d} head: galat vs pustaka {err:.1e} |", ", ".join(f"{v:.6g}" for v in mine))
    print("bias causal m = 1/2, 5 token:")
    for row in alibi_bias(5, 0.5):
        print("   ", ["−inf" if v == -math.inf else round(v, 2) + 0.0 for v in row])


if __name__ == "__main__":
    main()
