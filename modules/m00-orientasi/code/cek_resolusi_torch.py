"""Apa yang akan dipasang `pip install torch` di tiap platform? Diuji dengan resolusi uv, tanpa instalasi — M00 §6.

Tingkat verifikasi: [dijalankan] di mesin pembuat (Windows 11, uv 0.8.17), 24 Des 2026, untuk RESOLUSI
dependensi saja: `uv pip install --dry-run --python-platform <target>` menghitung paket yang akan dipasang
di platform lain tanpa mengunduh atau memasang apa pun. Instalasi sungguhan hanya dijalankan untuk jalur
Windows + CPU (venv kursus). Butuh uv di PATH dan internet (hanya metadata indeks).

Jalankan dari folder ini:  python cek_resolusi_torch.py
"""
import os
import re
import subprocess
import tempfile

KASUS = [  # (label, argumen tambahan, env tambahan)
    ("Windows, PyPI", ["--python-platform", "x86_64-pc-windows-msvc", "torch"], {}),
    ("Linux, PyPI", ["--python-platform", "x86_64-manylinux_2_28", "torch"], {}),
    ("Linux, --torch-backend=cpu", ["--python-platform", "x86_64-manylinux_2_28", "torch", "--torch-backend=cpu"], {}),
    ("Linux, indeks whl/cpu", ["--python-platform", "x86_64-manylinux_2_28", "torch",
                               "--index-url", "https://download.pytorch.org/whl/cpu"], {}),
    ("Windows, indeks whl/cu132", ["--python-platform", "x86_64-pc-windows-msvc", "torch",
                                   "--index-url", "https://download.pytorch.org/whl/cu132"], {}),
    ("macOS 14 arm64, PyPI", ["--python-platform", "aarch64-apple-darwin", "torch"], {"MACOSX_DEPLOYMENT_TARGET": "14.0"}),
    ("macOS 13 arm64, PyPI", ["--python-platform", "aarch64-apple-darwin", "torch"], {"MACOSX_DEPLOYMENT_TARGET": "13.0"}),
    ("macOS Intel, torch==2.16.0", ["--python-platform", "x86_64-apple-darwin", "torch==2.16.0"], {}),
]

with tempfile.TemporaryDirectory() as tmp:
    venv = os.path.join(tmp, "venv")
    subprocess.run(["uv", "venv", venv, "--python", "3.12", "-q"], check=True)
    for label, args, env in KASUS:
        p = subprocess.run(["uv", "pip", "install", "--python", venv, "--dry-run", *args],
                           capture_output=True, text=True, encoding="utf-8", env={**os.environ, **env})
        teks = p.stdout + p.stderr
        paket = re.findall(r"^ \+ (\S+)==(\S+)$", teks, flags=re.M)
        torch_v = next((v for n, v in paket if n == "torch"), None)
        gpu = [n for n, _ in paket if n.startswith(("nvidia-", "cuda-", "intel-")) or n == "triton"]
        if torch_v:
            print(f"{label:<30} torch {torch_v:<14} {len(paket):>2} paket, {len(gpu):>2} paket GPU")
        else:
            print(f"{label:<30} GAGAL: tidak ada wheel yang cocok untuk platform ini")
