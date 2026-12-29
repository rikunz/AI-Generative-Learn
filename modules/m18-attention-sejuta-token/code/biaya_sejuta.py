"""biaya_sejuta.py — model biaya kasar mixer urutan per skema: pasangan, memori cache, dan FLOPs per token.

Tingkat verifikasi: [dijalankan] (Python murni, < 1 detik). Ini HITUNGAN dari rumus dan config.json resmi, bukan pengukuran GPU.
Dasar: research/R18 §2.1, §2.2, §2.7 (biaya_model.py riset); lab "Biaya Sejuta Token" memakai rumus yang sama (porting JS).
Jalankan dari folder modul (modules/m18-attention-sejuta-token/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\biaya_sejuta.py

Yang diabaikan (lihat R18 §15): proyeksi Q/K/V/O, softmax, seleksi top-k, MTP, presisi FP8/FP4 bobot. Satuan cache:
byte untuk SATU sekuens sepanjang T; FLOPs: decode SATU token baru di posisi T. Total = mixer + 2·N_aktif (bila resmi).
"""
from __future__ import annotations

GiB = 2 ** 30


# ---- rumus per layer (b = byte per angka; cache dan FLOPs mixer untuk satu token di posisi T) ----
def full_layer(T, nh, nkv, dh, b=2):
    return dict(cache=2 * nkv * dh * b * T, flops=4 * nh * dh * T)


def sliding_layer(T, nh, nkv, dh, W, b=2):
    n = min(T, W)
    return dict(cache=2 * nkv * dh * b * n, flops=4 * nh * dh * n)


def mla_layer(T, nh, dc=512, dr=64, b=2):
    # cache laten + k_rope; decode "absorbed": skor 2·nh·(dc+dr)·T + campur 2·nh·dc·T
    return dict(cache=(dc + dr) * b * T, flops=2 * nh * (2 * dc + dr) * T)


def dsa_layer(T, nh, k=2048, Hi=64, di=128, dc=512, dr=64, b=2, bidx=1):
    # MLA atas top-k token + indexer yang menilai SEMUA T token (kunci indexer 1 byte/dim: asumsi FP8)
    return dict(cache=(dc + dr) * b * T + di * bidx * T, flops=2 * nh * (2 * dc + dr) * min(T, k) + 2 * Hi * di * T)


def csa_layer(T, nh, c=512, m=4, k=1024, win=128, Hi=64, di=128, bentry=576, bidx=1):
    ncomp = T // m                                         # hanya kelompok yang sudah lengkap
    return dict(cache=ncomp * (bentry + di * bidx) + min(T, win) * bentry,
                flops=4 * nh * c * (min(ncomp, k) + min(T, win)) + 2 * Hi * di * ncomp)


def hca_layer(T, nh, c=512, m=128, win=128, bentry=576):
    ncomp = T // m
    return dict(cache=ncomp * bentry + min(T, win) * bentry, flops=4 * nh * c * (ncomp + min(T, win)))


def swa_v4_layer(T, nh, c=512, win=128, bentry=576):
    return dict(cache=min(T, win) * bentry, flops=4 * nh * c * min(T, win))


def msa_layer(T, nh, nkv, dh, B=128, kblk=16, Hi=4, di=128, b=2):
    # K dan V SEMUA token tetap disimpan; yang jarang hanya komputasinya
    return dict(cache=2 * nkv * dh * b * T + di * b * T, flops=4 * nh * dh * min(T, B * kblk) + 2 * Hi * di * T)


def qsa_layer(T, nh, nkv, dh, budget=2048, m=4, Hi=4, di=128, b=2):
    return dict(cache=2 * nkv * dh * b * T + di * b * (T // m), flops=4 * nh * dh * min(T, budget + m - 1) + 2 * Hi * di * (T // m))


def gdn_layer(T, Hv, dk=128, dv=128, conv_ch=0, kconv=4, bstate=4, bconv=2):
    # state fp32 (mamba_ssm_dtype float32) + state konvolusi (kconv − 1) bf16; ± 7·dk·dv FLOPs per head per token
    return dict(cache=Hv * dk * dv * bstate + conv_ch * (kconv - 1) * bconv, flops=7 * Hv * dk * dv)


def preset(name, T):
    """Susunan layer dari config.json resmi (24 Des 2026). N_aktif hanya bila dinyatakan resmi."""
    if name == "llama31_8b":
        L, Nact = [full_layer(T, 32, 8, 128)] * 32, 8.03e9
    elif name == "gemma4_31b":
        L, Nact = [sliding_layer(T, 32, 16, 256, 1024)] * 50 + [full_layer(T, 32, 4, 512)] * 10, None
    elif name == "qwen35_397b":
        L, Nact = [full_layer(T, 32, 2, 256)] * 15 + [gdn_layer(T, 64, conv_ch=2 * 16 * 128 + 64 * 128)] * 45, 17e9
    elif name == "qwen4_35b":
        L, Nact = [qsa_layer(T, 16, 2, 256)] * 10 + [gdn_layer(T, 32, conv_ch=2 * 16 * 128 + 32 * 128)] * 30, 3e9
    elif name == "kimi_linear_48b":
        L, Nact = [mla_layer(T, 32)] * 7 + [gdn_layer(T, 32, conv_ch=3 * 32 * 128)] * 20, 3e9
    elif name == "deepseek_v32":
        L, Nact = [dsa_layer(T, 128)] * 61, 37e9
    elif name == "deepseek_v4_pro":
        L, Nact = [hca_layer(T, 128)] * 2 + [csa_layer(T, 128, k=1024), hca_layer(T, 128)] * 29 + [csa_layer(T, 128, k=1024)], 49e9
    elif name == "deepseek_v4_flash":
        L, Nact = [swa_v4_layer(T, 64)] * 2 + [csa_layer(T, 64, k=512), hca_layer(T, 64)] * 20 + [csa_layer(T, 64, k=512)], 13e9
    elif name == "minimax_m3":
        L, Nact = [full_layer(T, 64, 4, 128)] * 3 + [msa_layer(T, 64, 4, 128)] * 57, None
    else:
        raise KeyError(name)
    cache, fl = sum(x["cache"] for x in L), sum(x["flops"] for x in L)
    return dict(layers=len(L), cache_bytes=cache, cache_GiB=cache / GiB, attn_flops=fl, total_flops=fl + 2 * Nact if Nact else None)


PRESETS = ["llama31_8b", "gemma4_31b", "qwen35_397b", "qwen4_35b", "kimi_linear_48b", "deepseek_v32", "deepseek_v4_pro", "deepseek_v4_flash", "minimax_m3"]

if __name__ == "__main__":
    print("== 1. Attention penuh: pasangan dan memori satu matriks skor (satu head, satu layer)")
    for T in (10_000, 100_000, 1_000_000, 2 ** 20):
        print(f"T = {T:>9,}: T^2 = {T * T:.2e}  causal = {T * (T + 1) // 2:.2e}  fp16 = {2 * T * T / 1e9:,.1f} GB ({2 * T * T / GiB:,.1f} GiB)")

    print("\n== 2. FLOPs attention prefill vs parameter (model hipotetis: 60 layer, n_h d_h = 4096, N_aktif 17e9, non-causal)")
    for T in (10 ** 4, 10 ** 5, 10 ** 6):
        att, par = 4 * 4096 * T * T * 60, 2 * 17e9 * T
        print(f"T = {T:>9,}: attention {att:.2e}  parameter {par:.2e}  rasio {att / par:.2f}")
    print(f"rasio = 1 pada T = 2*17e9 / (4*4096*60) = {2 * 17e9 / (4 * 4096 * 60):,.0f} token")

    print("\n== 3. Attention jarang ber-indexer: FLOPs per query (dimensi MiniMax-M3: 64 head x 128; indexer 4 x 128; 2048 kunci)")
    t = 10 ** 6
    full, main, idx = 4 * 64 * 128 * t, 4 * 64 * 128 * 2048, 2 * 4 * 128 * t
    print(f"t = 1e6: penuh {full:.3e}  utama {main:.3e}  indexer {idx:.3e}  penuh/(utama+indexer) = {full / (main + idx):.1f}x"
          f"  porsi indexer {idx / (main + idx):.1%}  tanpa indexer {full / main:.0f}x")
    for T in (10 ** 6, 2 ** 20):
        s_full = 32768 * T * (T + 1) / 2
        s_main = 32768 * (2048 * 2049 / 2 + (T - 2048) * 2048)
        s_idx = 1024 * T * (T + 1) / 2
        print(f"rata-rata prefill T = {T:,}: {s_full / (s_main + s_idx):.1f}x (klaim MiniMax 28.4x)")
    for T in (10 ** 4, 10 ** 5, 10 ** 6):
        print(f"teori T*min(T, kB) vs T^2, kB = 2048, T = {T:,}: {T / min(T, 2048):.1f}x")
    T = 131072
    dense, main, idx = 2 * 128 * 1088 * T, 2 * 128 * 1088 * 2048, 2 * 64 * 128 * T
    print(f"DSA per query di 128K (MLA 128 head, absorbed): padat {dense:.3e} utama {main:.3e} indexer {idx:.3e}"
          f" -> {dense / (main + idx):.1f}x (indexer FP8 dihitung separuh: {dense / (main + idx / 2):.1f}x)")

    print("\n== 4. Preset: cache satu sekuens (GiB) dan FLOPs per token di posisi T")
    for T in (4096, 131072, 1048576):
        print(f"-- T = {T:,}")
        for n in PRESETS:
            r = preset(n, T)
            tot = "-" if r["total_flops"] is None else f"{r['total_flops']:.3e}"
            print(f"   {n:18s} L={r['layers']:2d} cache={r['cache_GiB']:9.4f} GiB  mixer/token={r['attn_flops']:.3e}  total/token={tot}")

    print("\n== 5. Cek klaim DeepSeek-V4 terhadap V3.2 (hitungan kasar, bukan FLOPs FP8 setara versi paper)")
    for T in (4096, 131072, 1048576):
        a, p, f = preset("deepseek_v32", T), preset("deepseek_v4_pro", T), preset("deepseek_v4_flash", T)
        print(f"T = {T:>9,}: V4-Pro/V3.2 FLOPs {p['total_flops'] / a['total_flops']:.3f}  cache {p['cache_bytes'] / a['cache_bytes']:.3f}"
              f" | V4-Flash/V3.2 FLOPs {f['total_flops'] / a['total_flops']:.3f}  cache {f['cache_bytes'] / a['cache_bytes']:.3f}")
    T = 1048576
    p, f = preset("deepseek_v4_pro", T), preset("deepseek_v4_flash", T)
    v32fp8 = 61 * (640 + 128) * T                          # V3.2 bila cache MLA ± 640 B/token/layer (gaya FP8) + 128 B indexer
    print(f"cache V4-Pro / V3.2 (FP8) @1M = {p['cache_bytes'] / v32fp8:.3f}; V4-Flash = {f['cache_bytes'] / v32fp8:.3f}")
    print(f"cache V4-Pro / GQA 8 KV x 128 bf16 (61 layer) @1M = {p['cache_bytes'] / (61 * 2 * 8 * 128 * 2 * T):.4f}")
    q35 = preset("qwen35_397b", T)
    print(f"Qwen3.5-397B @1M: {q35['cache_GiB']:.2f} GiB; bila 60 layer penuh berdimensi sama: {60 * 2 * 2 * 256 * 2 * T / GiB:.1f} GiB;"
          f" state linear 45 layer: {45 * 64 * 128 * 128 * 4 / 2 ** 20:.0f} MiB")
