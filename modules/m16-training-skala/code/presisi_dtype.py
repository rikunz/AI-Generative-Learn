r"""Format angka untuk training: jangkauan, ketelitian, pembulatan, dan alasan loss scaling (M16 · s-presisi).

Tingkat verifikasi: [dijalankan] — hanya operasi tensor kecil di CPU, < 5 detik.

Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\presisi_dtype.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

torch.set_num_threads(4)
print("torch", torch.__version__)

# 1) tabel torch.finfo: bit tanda/eksponen/mantisa, eps, maksimum, normal terkecil ---------------------------
BITS = {torch.float32: "1/8/23", torch.bfloat16: "1/8/7", torch.float16: "1/5/10",
        torch.float8_e4m3fn: "1/4/3", torch.float8_e5m2: "1/5/2"}
print(f"\n{'dtype':22s} {'S/E/M':7s} {'eps':>10s} {'maks':>11s} {'normal terkecil':>16s}")
for dt, sem in BITS.items():
    fi = torch.finfo(dt)
    print(f"{str(dt):22s} {sem:7s} {fi.eps:10.4g} {fi.max:11.4g} {fi.smallest_normal:16.4g}")
print("dtype 4-bit/skala yang dikenal torch:", [n for n in dir(torch) if n.startswith(("float4", "float8_e8"))])

# 2) pembulatan nyata --------------------------------------------------------------------------------------
def to(x, dt):
    return torch.tensor(x, dtype=torch.float32).to(dt).float().item()

print("\npembulatan:")
print("  70000      -> fp16", to(70000.0, torch.float16), "| bf16", to(70000.0, torch.bfloat16))
print("  1e-8       -> fp16", to(1e-8, torch.float16), "| bf16", to(1e-8, torch.bfloat16))
print("  1 + 2^-8   -> bf16", to(1 + 2**-8, torch.bfloat16), "| fp16", to(1 + 2**-8, torch.float16))
print("  257        -> bf16", to(257.0, torch.bfloat16))
print("  500        -> e4m3fn", to(500.0, torch.float8_e4m3fn), "(jenuh di maks 448)")
print("  0.3        -> e4m3fn", to(0.3, torch.float8_e4m3fn))

# 3) mengapa master weights fp32: update kecil hilang di bf16 ------------------------------------------------
w_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
w_fp32 = torch.tensor(1.0, dtype=torch.float32)
for _ in range(100):                               # 100 langkah, tiap langkah update 1e-3
    w_bf16 = w_bf16 + torch.tensor(1e-3, dtype=torch.bfloat16)
    w_fp32 = w_fp32 + 1e-3
print(f"\n100 update × 0,001 pada bobot 1,0: bf16 → {w_bf16.item():.4f} | fp32 → {w_fp32.item():.4f}")

# 4) mengapa fp16 butuh loss scaling: gradien kecil menjadi nol --------------------------------------------
g = torch.tensor([1e-8, 3e-6, 1e-4], dtype=torch.float32)       # contoh gradien kecil
print("\ngradien fp32            :", g.tolist())
print("langsung ke fp16        :", g.half().float().tolist())
S = 65536.0                                                     # init_scale GradScaler (2^16)
scaled = (g * S).half()                                         # loss × S → gradien ikut × S
print("× 65536 lalu ke fp16    :", scaled.float().tolist())
print("dibagi 65536 lagi (fp32):", (scaled.float() / S).tolist())
